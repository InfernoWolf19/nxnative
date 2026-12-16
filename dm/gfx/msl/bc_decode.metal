// GPU BC1-BC7 (DXT / RGTC / BPTC / BC6H) block decoder for OSes without Metal BC texture formats (iOS 16.0-16.3).
// Decodes block-compressed payloads into uncompressed pixel buffers before buffer-to-texture copies.
// Format codes are NVNformat (0x41..0x50).
#include <metal_stdlib>
using namespace metal;

struct P {
  ulong soff, doff, srow, simg, drow, dimg;
  uint w, h, fmt, _pad;
};

static inline uint ld16(device const uchar *p) {
  return uint(p[0]) | (uint(p[1]) << 8);
}

static inline uint ld32(device const uchar *p) {
  return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

static inline ulong ld48(device const uchar *p) {
  return ulong(ld32(p)) | (ulong(ld16(p + 4)) << 32);
}

static inline uint bc1_rgb565(uint c) {
  uint r = (c >> 11) & 31u;
  uint g = (c >> 5) & 63u;
  uint b = c & 31u;
  r = (r << 3) | (r >> 2);
  g = (g << 2) | (g >> 4);
  b = (b << 3) | (b >> 2);
  return r | (g << 8) | (b << 16);
}

static inline void bc1_palette(uint c0, uint c1, bool is_bc1, bool punchthrough, thread uchar4 pal[4]) {
  uint p0 = bc1_rgb565(c0), p1 = bc1_rgb565(c1);
  uint r0 = p0 & 255u, g0 = (p0 >> 8) & 255u, b0 = (p0 >> 16) & 255u;
  uint r1 = p1 & 255u, g1 = (p1 >> 8) & 255u, b1 = (p1 >> 16) & 255u;
  pal[0] = uchar4(r0, g0, b0, 255);
  pal[1] = uchar4(r1, g1, b1, 255);
  if (c0 > c1 || !is_bc1) {
    pal[2] = uchar4((2u * r0 + r1) / 3u, (2u * g0 + g1) / 3u, (2u * b0 + b1) / 3u, 255);
    pal[3] = uchar4((r0 + 2u * r1) / 3u, (g0 + 2u * g1) / 3u, (b0 + 2u * b1) / 3u, 255);
  } else {
    pal[2] = uchar4((r0 + r1) >> 1, (g0 + g1) >> 1, (b0 + b1) >> 1, 255);
    pal[3] = uchar4(0, 0, 0, punchthrough ? 0 : 255);
  }
}

static inline uchar bc4_unorm_eval(uchar a0, uchar a1, uint idx) {
  if (idx == 0u) return a0;
  if (idx == 1u) return a1;
  uint e0 = a0, e1 = a1;
  if (e0 > e1) return uchar(((8u - idx) * e0 + (idx - 1u) * e1 + 3u) / 7u);
  if (idx == 6u) return 0;
  if (idx == 7u) return 255;
  return uchar(((6u - idx) * e0 + (idx - 1u) * e1 + 2u) / 5u);
}

static inline uchar bc4_snorm_eval(char a0, char a1, uint idx) {
  int e0 = (a0 == -128) ? -127 : int(a0);
  int e1 = (a1 == -128) ? -127 : int(a1);
  if (idx == 0u) return uchar(char(e0));
  if (idx == 1u) return uchar(char(e1));
  int v;
  if (e0 > e1) {
    v = int((8 - int(idx)) * e0 + (int(idx) - 1) * e1);
    v = (v >= 0) ? (v + 3) / 7 : (v - 3) / 7;
  } else {
    if (idx == 6u) v = -127;
    else if (idx == 7u) v = 127;
    else {
      v = int((6 - int(idx)) * e0 + (int(idx) - 1) * e1);
      v = (v >= 0) ? (v + 2) / 5 : (v - 2) / 5;
    }
  }
  return uchar(char(clamp(v, -127, 127)));
}

static inline uint get_bits(ulong lo, ulong hi, thread uint &pos, uint n) {
  if (n == 0u) return 0u;
  uint shift = pos & 63u;
  uint mask = (n == 32u) ? 0xFFFFFFFFu : ((1u << n) - 1u);
  uint val;
  if (pos < 64u) {
    val = uint(lo >> shift);
    if (shift + n > 64u) val |= uint(hi << (64u - shift));
  } else {
    val = uint(hi >> shift);
  }
  pos += n;
  return val & mask;
}

static inline int sign_extend(int v, int bits) {
  int m = 1 << (bits - 1);
  v &= (1 << bits) - 1;
  return (v ^ m) - m;
}

// Verified partition tables (DirectXTex BC6HBC7.cpp)
constant ushort k_p2[64] = {
  0xccccu, 0x8888u, 0xeeeeu, 0xecc8u, 0xc880u, 0xfeecu, 0xfec8u, 0xec80u,
  0xc800u, 0xffecu, 0xfe80u, 0xe800u, 0xffe8u, 0xff00u, 0xfff0u, 0xf000u,
  0xf710u, 0x008eu, 0x7100u, 0x08ceu, 0x008cu, 0x7310u, 0x3100u, 0x8cceu,
  0x088cu, 0x3110u, 0x6666u, 0x366cu, 0x17e8u, 0x0ff0u, 0x718eu, 0x399cu,
  0xaaaau, 0xf0f0u, 0x5a5au, 0x33ccu, 0x3c3cu, 0x55aau, 0x9696u, 0xa55au,
  0x73ceu, 0x13c8u, 0x324cu, 0x3bdcu, 0x6996u, 0xc33cu, 0x9966u, 0x0660u,
  0x0272u, 0x04e4u, 0x4e40u, 0x2720u, 0xc936u, 0x936cu, 0x39c6u, 0x639cu,
  0x9336u, 0x9cc6u, 0x817eu, 0xe718u, 0xccf0u, 0x0fccu, 0x7744u, 0xee22u,
};

constant uint k_p3[64] = {
  0xaa685050u, 0x6a5a5040u, 0x5a5a4200u, 0x5450a0a8u,
  0xa5a50000u, 0xa0a05050u, 0x5555a0a0u, 0x5a5a5050u,
  0xaa550000u, 0xaa555500u, 0xaaaa5500u, 0x90909090u,
  0x94949494u, 0xa4a4a4a4u, 0xa9a59450u, 0x2a0a4250u,
  0xa5945040u, 0x0a425054u, 0xa5a5a500u, 0x55a0a0a0u,
  0xa8a85454u, 0x6a6a4040u, 0xa4a45000u, 0x1a1a0500u,
  0x0050a4a4u, 0xaaa59090u, 0x14696914u, 0x69691400u,
  0xa08585a0u, 0xaa821414u, 0x50a4a450u, 0x6a5a0200u,
  0xa9a58000u, 0x5090a0a8u, 0xa8a09050u, 0x24242424u,
  0x00aa5500u, 0x24924924u, 0x24499224u, 0x50a50a50u,
  0x500aa550u, 0xaaaa4444u, 0x66660000u, 0xa5a0a5a0u,
  0x50a050a0u, 0x69286928u, 0x44aaaa44u, 0x66666600u,
  0xaa444444u, 0x54a854a8u, 0x95809580u, 0x96969600u,
  0xa85454a8u, 0x80959580u, 0xaa141414u, 0x96960000u,
  0xaaaa1414u, 0xa05050a0u, 0xa0a5a5a0u, 0x96000000u,
  0x40804080u, 0xa9a8a9a8u, 0xaaaaaa44u, 0x2a4a5254u,
};

constant uchar k_f2[64] = {
  15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
  15,  2,  8,  2,  2,  8,  8, 15,  2,  8,  2,  2,  8,  8,  2,  2,
  15, 15,  6,  8,  2,  8, 15, 15,  2,  8,  2,  2,  2, 15, 15,  6,
   6,  2,  6,  8, 15, 15,  2,  2, 15, 15, 15, 15, 15,  2,  2, 15,
};

constant uchar k_f3[64] = {
  0xf3u, 0x83u, 0x8fu, 0x3fu, 0xf8u, 0xf3u, 0x3fu, 0x8fu, 0xf8u, 0xf8u, 0xf6u, 0xf6u, 0xf6u, 0xf5u, 0xf3u, 0x83u,
  0xf3u, 0x83u, 0xf8u, 0x3fu, 0xf3u, 0x83u, 0xf6u, 0x8au, 0x35u, 0xf8u, 0x68u, 0xa6u, 0xf8u, 0xf5u, 0xafu, 0x8fu,
  0xf8u, 0x3fu, 0xf3u, 0xa5u, 0xa6u, 0x8au, 0x98u, 0xafu, 0x6fu, 0xf3u, 0x8fu, 0xf5u, 0x3fu, 0x6fu, 0x6fu, 0x8fu,
  0xf3u, 0x3fu, 0xf5u, 0xf5u, 0xf5u, 0xf8u, 0xf5u, 0xfau, 0xf5u, 0xfau, 0xf8u, 0xfdu, 0x3fu, 0xfcu, 0xf3u, 0x83u,
};

constant uchar k_w2[4]  = { 0, 21, 43, 64 };
constant uchar k_w3[8]  = { 0, 9, 18, 27, 37, 46, 55, 64 };
constant uchar k_w4[16] = { 0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64 };

// BC6H descriptor tables (DirectXTex D3DX_BC6H::ms_aDesc[14][82])
// High nibble = field (0=NA, 1=M, 2=D, 3=RW, 4=RX, 5=RY, 6=RZ, 7=GW, 8=GX, 9=GY, 10=GZ, 11=BW, 12=BX, 13=BY, 14=BZ), low nibble = bit index.
constant uchar k_bc6h_desc[14][82] = {
  { 0x10u, 0x11u, 0x94u, 0xd4u, 0xe4u, 0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0x36u, 0x37u, 0x38u, 0x39u, 0x70u, 0x71u, 0x72u, 0x73u, 0x74u, 0x75u, 0x76u, 0x77u, 0x78u, 0x79u, 0xb0u, 0xb1u, 0xb2u, 0xb3u, 0xb4u, 0xb5u, 0xb6u, 0xb7u, 0xb8u, 0xb9u, 0x40u, 0x41u, 0x42u, 0x43u, 0x44u, 0xa4u, 0x90u, 0x91u, 0x92u, 0x93u, 0x80u, 0x81u, 0x82u, 0x83u, 0x84u, 0xe0u, 0xa0u, 0xa1u, 0xa2u, 0xa3u, 0xc0u, 0xc1u, 0xc2u, 0xc3u, 0xc4u, 0xe1u, 0xd0u, 0xd1u, 0xd2u, 0xd3u, 0x50u, 0x51u, 0x52u, 0x53u, 0x54u, 0xe2u, 0x60u, 0x61u, 0x62u, 0x63u, 0x64u, 0xe3u, 0x20u, 0x21u, 0x22u, 0x23u, 0x24u },
  { 0x10u, 0x11u, 0x95u, 0xa4u, 0xa5u, 0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0x36u, 0xe0u, 0xe1u, 0xd4u, 0x70u, 0x71u, 0x72u, 0x73u, 0x74u, 0x75u, 0x76u, 0xd5u, 0xe2u, 0x94u, 0xb0u, 0xb1u, 0xb2u, 0xb3u, 0xb4u, 0xb5u, 0xb6u, 0xe3u, 0xe5u, 0xe4u, 0x40u, 0x41u, 0x42u, 0x43u, 0x44u, 0x45u, 0x90u, 0x91u, 0x92u, 0x93u, 0x80u, 0x81u, 0x82u, 0x83u, 0x84u, 0x85u, 0xa0u, 0xa1u, 0xa2u, 0xa3u, 0xc0u, 0xc1u, 0xc2u, 0xc3u, 0xc4u, 0xc5u, 0xd0u, 0xd1u, 0xd2u, 0xd3u, 0x50u, 0x51u, 0x52u, 0x53u, 0x54u, 0x55u, 0x60u, 0x61u, 0x62u, 0x63u, 0x64u, 0x65u, 0x20u, 0x21u, 0x22u, 0x23u, 0x24u },
  { 0x10u, 0x11u, 0x12u, 0x13u, 0x14u, 0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0x36u, 0x37u, 0x38u, 0x39u, 0x70u, 0x71u, 0x72u, 0x73u, 0x74u, 0x75u, 0x76u, 0x77u, 0x78u, 0x79u, 0xb0u, 0xb1u, 0xb2u, 0xb3u, 0xb4u, 0xb5u, 0xb6u, 0xb7u, 0xb8u, 0xb9u, 0x40u, 0x41u, 0x42u, 0x43u, 0x44u, 0x3au, 0x90u, 0x91u, 0x92u, 0x93u, 0x80u, 0x81u, 0x82u, 0x83u, 0x7au, 0xe0u, 0xa0u, 0xa1u, 0xa2u, 0xa3u, 0xc0u, 0xc1u, 0xc2u, 0xc3u, 0xbau, 0xe1u, 0xd0u, 0xd1u, 0xd2u, 0xd3u, 0x50u, 0x51u, 0x52u, 0x53u, 0x54u, 0xe2u, 0x60u, 0x61u, 0x62u, 0x63u, 0x64u, 0xe3u, 0x20u, 0x21u, 0x22u, 0x23u, 0x24u },
  { 0x10u, 0x11u, 0x12u, 0x13u, 0x14u, 0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0x36u, 0x37u, 0x38u, 0x39u, 0x70u, 0x71u, 0x72u, 0x73u, 0x74u, 0x75u, 0x76u, 0x77u, 0x78u, 0x79u, 0xb0u, 0xb1u, 0xb2u, 0xb3u, 0xb4u, 0xb5u, 0xb6u, 0xb7u, 0xb8u, 0xb9u, 0x40u, 0x41u, 0x42u, 0x43u, 0x3au, 0xa4u, 0x90u, 0x91u, 0x92u, 0x93u, 0x80u, 0x81u, 0x82u, 0x83u, 0x84u, 0x7au, 0xa0u, 0xa1u, 0xa2u, 0xa3u, 0xc0u, 0xc1u, 0xc2u, 0xc3u, 0xbau, 0xe1u, 0xd0u, 0xd1u, 0xd2u, 0xd3u, 0x50u, 0x51u, 0x52u, 0x53u, 0xe0u, 0xe2u, 0x60u, 0x61u, 0x62u, 0x63u, 0x94u, 0xe3u, 0x20u, 0x21u, 0x22u, 0x23u, 0x24u },
  { 0x10u, 0x11u, 0x12u, 0x13u, 0x14u, 0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0x36u, 0x37u, 0x38u, 0x39u, 0x70u, 0x71u, 0x72u, 0x73u, 0x74u, 0x75u, 0x76u, 0x77u, 0x78u, 0x79u, 0xb0u, 0xb1u, 0xb2u, 0xb3u, 0xb4u, 0xb5u, 0xb6u, 0xb7u, 0xb8u, 0xb9u, 0x40u, 0x41u, 0x42u, 0x43u, 0x3au, 0xd4u, 0x90u, 0x91u, 0x92u, 0x93u, 0x80u, 0x81u, 0x82u, 0x83u, 0x7au, 0xe0u, 0xa0u, 0xa1u, 0xa2u, 0xa3u, 0xc0u, 0xc1u, 0xc2u, 0xc3u, 0xc4u, 0xbau, 0xd0u, 0xd1u, 0xd2u, 0xd3u, 0x50u, 0x51u, 0x52u, 0x53u, 0xe1u, 0xe2u, 0x60u, 0x61u, 0x62u, 0x63u, 0xe4u, 0xe3u, 0x20u, 0x21u, 0x22u, 0x23u, 0x24u },
  { 0x10u, 0x11u, 0x12u, 0x13u, 0x14u, 0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0x36u, 0x37u, 0x38u, 0xd4u, 0x70u, 0x71u, 0x72u, 0x73u, 0x74u, 0x75u, 0x76u, 0x77u, 0x78u, 0x94u, 0xb0u, 0xb1u, 0xb2u, 0xb3u, 0xb4u, 0xb5u, 0xb6u, 0xb7u, 0xb8u, 0xe4u, 0x40u, 0x41u, 0x42u, 0x43u, 0x44u, 0xa4u, 0x90u, 0x91u, 0x92u, 0x93u, 0x80u, 0x81u, 0x82u, 0x83u, 0x84u, 0xe0u, 0xa0u, 0xa1u, 0xa2u, 0xa3u, 0xc0u, 0xc1u, 0xc2u, 0xc3u, 0xc4u, 0xe1u, 0xd0u, 0xd1u, 0xd2u, 0xd3u, 0x50u, 0x51u, 0x52u, 0x53u, 0x54u, 0xe2u, 0x60u, 0x61u, 0x62u, 0x63u, 0x64u, 0xe3u, 0x20u, 0x21u, 0x22u, 0x23u, 0x24u },
  { 0x10u, 0x11u, 0x12u, 0x13u, 0x14u, 0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0x36u, 0x37u, 0xa4u, 0xd4u, 0x70u, 0x71u, 0x72u, 0x73u, 0x74u, 0x75u, 0x76u, 0x77u, 0xe2u, 0x94u, 0xb0u, 0xb1u, 0xb2u, 0xb3u, 0xb4u, 0xb5u, 0xb6u, 0xb7u, 0xe3u, 0xe4u, 0x40u, 0x41u, 0x42u, 0x43u, 0x44u, 0x45u, 0x90u, 0x91u, 0x92u, 0x93u, 0x80u, 0x81u, 0x82u, 0x83u, 0x84u, 0xe0u, 0xa0u, 0xa1u, 0xa2u, 0xa3u, 0xc0u, 0xc1u, 0xc2u, 0xc3u, 0xc4u, 0xe1u, 0xd0u, 0xd1u, 0xd2u, 0xd3u, 0x50u, 0x51u, 0x52u, 0x53u, 0x54u, 0x55u, 0x60u, 0x61u, 0x62u, 0x63u, 0x64u, 0x65u, 0x20u, 0x21u, 0x22u, 0x23u, 0x24u },
  { 0x10u, 0x11u, 0x12u, 0x13u, 0x14u, 0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0x36u, 0x37u, 0xe0u, 0xd4u, 0x70u, 0x71u, 0x72u, 0x73u, 0x74u, 0x75u, 0x76u, 0x77u, 0x95u, 0x94u, 0xb0u, 0xb1u, 0xb2u, 0xb3u, 0xb4u, 0xb5u, 0xb6u, 0xb7u, 0xa5u, 0xe4u, 0x40u, 0x41u, 0x42u, 0x43u, 0x44u, 0xa4u, 0x90u, 0x91u, 0x92u, 0x93u, 0x80u, 0x81u, 0x82u, 0x83u, 0x84u, 0x85u, 0xa0u, 0xa1u, 0xa2u, 0xa3u, 0xc0u, 0xc1u, 0xc2u, 0xc3u, 0xc4u, 0xe1u, 0xd0u, 0xd1u, 0xd2u, 0xd3u, 0x50u, 0x51u, 0x52u, 0x53u, 0x54u, 0xe2u, 0x60u, 0x61u, 0x62u, 0x63u, 0x64u, 0xe3u, 0x20u, 0x21u, 0x22u, 0x23u, 0x24u },
  { 0x10u, 0x11u, 0x12u, 0x13u, 0x14u, 0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0x36u, 0x37u, 0xe1u, 0xd4u, 0x70u, 0x71u, 0x72u, 0x73u, 0x74u, 0x75u, 0x76u, 0x77u, 0xd5u, 0x94u, 0xb0u, 0xb1u, 0xb2u, 0xb3u, 0xb4u, 0xb5u, 0xb6u, 0xb7u, 0xe5u, 0xe4u, 0x40u, 0x41u, 0x42u, 0x43u, 0x44u, 0xa4u, 0x90u, 0x91u, 0x92u, 0x93u, 0x80u, 0x81u, 0x82u, 0x83u, 0x84u, 0xe0u, 0xa0u, 0xa1u, 0xa2u, 0xa3u, 0xc0u, 0xc1u, 0xc2u, 0xc3u, 0xc4u, 0xc5u, 0xd0u, 0xd1u, 0xd2u, 0xd3u, 0x50u, 0x51u, 0x52u, 0x53u, 0x54u, 0xe2u, 0x60u, 0x61u, 0x62u, 0x63u, 0x64u, 0xe3u, 0x20u, 0x21u, 0x22u, 0x23u, 0x24u },
  { 0x10u, 0x11u, 0x12u, 0x13u, 0x14u, 0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0xa4u, 0xe0u, 0xe1u, 0xd4u, 0x70u, 0x71u, 0x72u, 0x73u, 0x74u, 0x75u, 0x95u, 0xd5u, 0xe2u, 0x94u, 0xb0u, 0xb1u, 0xb2u, 0xb3u, 0xb4u, 0xb5u, 0xa5u, 0xe3u, 0xe5u, 0xe4u, 0x40u, 0x41u, 0x42u, 0x43u, 0x44u, 0x45u, 0x90u, 0x91u, 0x92u, 0x93u, 0x80u, 0x81u, 0x82u, 0x83u, 0x84u, 0x85u, 0xa0u, 0xa1u, 0xa2u, 0xa3u, 0xc0u, 0xc1u, 0xc2u, 0xc3u, 0xc4u, 0xc5u, 0xd0u, 0xd1u, 0xd2u, 0xd3u, 0x50u, 0x51u, 0x52u, 0x53u, 0x54u, 0x55u, 0x60u, 0x61u, 0x62u, 0x63u, 0x64u, 0x65u, 0x20u, 0x21u, 0x22u, 0x23u, 0x24u },
  { 0x10u, 0x11u, 0x12u, 0x13u, 0x14u, 0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0x36u, 0x37u, 0x38u, 0x39u, 0x70u, 0x71u, 0x72u, 0x73u, 0x74u, 0x75u, 0x76u, 0x77u, 0x78u, 0x79u, 0xb0u, 0xb1u, 0xb2u, 0xb3u, 0xb4u, 0xb5u, 0xb6u, 0xb7u, 0xb8u, 0xb9u, 0x40u, 0x41u, 0x42u, 0x43u, 0x44u, 0x45u, 0x46u, 0x47u, 0x48u, 0x49u, 0x80u, 0x81u, 0x82u, 0x83u, 0x84u, 0x85u, 0x86u, 0x87u, 0x88u, 0x89u, 0xc0u, 0xc1u, 0xc2u, 0xc3u, 0xc4u, 0xc5u, 0xc6u, 0xc7u, 0xc8u, 0xc9u, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0 },
  { 0x10u, 0x11u, 0x12u, 0x13u, 0x14u, 0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0x36u, 0x37u, 0x38u, 0x39u, 0x70u, 0x71u, 0x72u, 0x73u, 0x74u, 0x75u, 0x76u, 0x77u, 0x78u, 0x79u, 0xb0u, 0xb1u, 0xb2u, 0xb3u, 0xb4u, 0xb5u, 0xb6u, 0xb7u, 0xb8u, 0xb9u, 0x40u, 0x41u, 0x42u, 0x43u, 0x44u, 0x45u, 0x46u, 0x47u, 0x48u, 0x3au, 0x80u, 0x81u, 0x82u, 0x83u, 0x84u, 0x85u, 0x86u, 0x87u, 0x88u, 0x7au, 0xc0u, 0xc1u, 0xc2u, 0xc3u, 0xc4u, 0xc5u, 0xc6u, 0xc7u, 0xc8u, 0xbau, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0 },
  { 0x10u, 0x11u, 0x12u, 0x13u, 0x14u, 0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0x36u, 0x37u, 0x38u, 0x39u, 0x70u, 0x71u, 0x72u, 0x73u, 0x74u, 0x75u, 0x76u, 0x77u, 0x78u, 0x79u, 0xb0u, 0xb1u, 0xb2u, 0xb3u, 0xb4u, 0xb5u, 0xb6u, 0xb7u, 0xb8u, 0xb9u, 0x40u, 0x41u, 0x42u, 0x43u, 0x44u, 0x45u, 0x46u, 0x47u, 0x3bu, 0x3au, 0x80u, 0x81u, 0x82u, 0x83u, 0x84u, 0x85u, 0x86u, 0x87u, 0x7bu, 0x7au, 0xc0u, 0xc1u, 0xc2u, 0xc3u, 0xc4u, 0xc5u, 0xc6u, 0xc7u, 0xbbu, 0xbau, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0 },
  { 0x10u, 0x11u, 0x12u, 0x13u, 0x14u, 0x30u, 0x31u, 0x32u, 0x33u, 0x34u, 0x35u, 0x36u, 0x37u, 0x38u, 0x39u, 0x70u, 0x71u, 0x72u, 0x73u, 0x74u, 0x75u, 0x76u, 0x77u, 0x78u, 0x79u, 0xb0u, 0xb1u, 0xb2u, 0xb3u, 0xb4u, 0xb5u, 0xb6u, 0xb7u, 0xb8u, 0xb9u, 0x40u, 0x41u, 0x42u, 0x43u, 0x3fu, 0x3eu, 0x3du, 0x3cu, 0x3bu, 0x3au, 0x80u, 0x81u, 0x82u, 0x83u, 0x7fu, 0x7eu, 0x7du, 0x7cu, 0x7bu, 0x7au, 0xc0u, 0xc1u, 0xc2u, 0xc3u, 0xbfu, 0xbeu, 0xbdu, 0xbcu, 0xbbu, 0xbau, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0 },
};

constant char k_bc6h_mode_to_info[32] = {
   0,  1,  2, 10, -1, -1,  3, 11, -1, -1,  4, 12, -1, -1,  5, 13,
  -1, -1,  6, -1, -1, -1,  7, -1, -1, -1,  8, -1, -1, -1,  9, -1
};
constant uchar k_bc6h_parts[14]  = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0 };
constant uchar k_bc6h_xform[14]  = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1 };
constant uchar k_bc6h_iprec[14]  = { 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4 };
constant uchar4 k_bc6h_p0[14] = {
  uchar4(10,10,10,0), uchar4(7,7,7,0),   uchar4(11,11,11,0), uchar4(11,11,11,0),
  uchar4(11,11,11,0), uchar4(9,9,9,0),   uchar4(8,8,8,0),    uchar4(8,8,8,0),
  uchar4(8,8,8,0),    uchar4(6,6,6,0),   uchar4(10,10,10,0), uchar4(11,11,11,0),
  uchar4(12,12,12,0), uchar4(16,16,16,0),
};
constant uchar4 k_bc6h_p1[14] = {
  uchar4(5,5,5,0), uchar4(6,6,6,0), uchar4(5,4,4,0), uchar4(4,5,4,0),
  uchar4(4,4,5,0), uchar4(5,5,5,0), uchar4(6,5,5,0), uchar4(5,6,5,0),
  uchar4(5,5,6,0), uchar4(6,6,6,0), uchar4(10,10,10,0), uchar4(9,9,9,0),
  uchar4(8,8,8,0), uchar4(4,4,4,0),
};

static inline int bc6h_unq(int comp, uchar bits, bool bSigned) {
  if (bSigned) {
    if (bits >= 16) return comp;
    int s = 0;
    if (comp < 0) { s = 1; comp = -comp; }
    int unq;
    if (comp == 0) unq = 0;
    else if (comp >= ((1 << (bits - 1)) - 1)) unq = 0x7FFF;
    else unq = ((comp << 15) + 0x4000) >> (bits - 1);
    return s ? -unq : unq;
  } else {
    if (bits >= 15) return comp;
    if (comp == 0) return 0;
    if (comp == ((1 << bits) - 1)) return 0xFFFF;
    return ((comp << 16) + 0x8000) >> bits;
  }
}

static inline int bc6h_finish(int comp, bool bSigned) {
  if (bSigned) return (comp < 0) ? -(((-comp) * 31) >> 5) : ((comp * 31) >> 5);
  return (comp * 31) >> 6;
}

static inline ushort bc6h_to_f16(int comp, bool bSigned) {
  if (bSigned) {
    if (comp < 0) return ushort(0x8000 | min(-comp, 0x7BFF));
    return ushort(min(comp, 0x7BFF));
  }
  return ushort(clamp(comp, 0, 0x7BFF));
}

static inline void decode_bc6h(ulong lo, ulong hi, bool bSigned, thread ushort4 out[16]) {
  uint pos = 0u;
  uint mode = get_bits(lo, hi, pos, 2u);
  if (mode != 0u && mode != 1u) mode = (get_bits(lo, hi, pos, 3u) << 2) | mode;
  int info_idx = (mode < 32u) ? int(k_bc6h_mode_to_info[mode]) : -1;
  if (info_idx < 0) {
    for (uint i = 0; i < 16u; i++) out[i] = ushort4(0u, 0u, 0u, 0x3C00u);
    return;
  }
  uint parts = k_bc6h_parts[info_idx];
  uint hdr_bits = parts ? 82u : 65u;
  int ep[12];
  for (int i = 0; i < 12; i++) ep[i] = 0;
  uint shape = 0u;
  for (uint b = pos; b < hdr_bits; b++) {
    uint bit = get_bits(lo, hi, pos, 1u);
    if (!bit) continue;
    uchar d = k_bc6h_desc[info_idx][b];
    uint fld = d >> 4;
    uint bi = d & 15u;
    if (fld == 2u) shape |= (1u << bi);
    else if (fld >= 3u) {
      // 3..6 -> R (0,3,6,9), 7..10 -> G (1,4,7,10), 11..14 -> B (2,5,8,11)
      uint f0 = fld - 3u;
      uint ch = f0 >> 2;
      uint sub = f0 & 3u;
      ep[sub * 3u + ch] |= int(1u << bi);
    }
  }
  shape &= 31u;
  uchar4 p0 = k_bc6h_p0[info_idx];
  uchar4 p1 = k_bc6h_p1[info_idx];
  if (bSigned) {
    ep[0] = sign_extend(ep[0], p0.x);
    ep[1] = sign_extend(ep[1], p0.y);
    ep[2] = sign_extend(ep[2], p0.z);
  }
  bool xform = k_bc6h_xform[info_idx] != 0;
  if (bSigned || xform) {
    ep[3] = sign_extend(ep[3], p1.x);
    ep[4] = sign_extend(ep[4], p1.y);
    ep[5] = sign_extend(ep[5], p1.z);
    if (parts) {
      ep[6]  = sign_extend(ep[6],  p1.x);
      ep[7]  = sign_extend(ep[7],  p1.y);
      ep[8]  = sign_extend(ep[8],  p1.z);
      ep[9]  = sign_extend(ep[9],  p1.x);
      ep[10] = sign_extend(ep[10], p1.y);
      ep[11] = sign_extend(ep[11], p1.z);
    }
  }
  if (xform) {
    int mr = (1 << p0.x) - 1, mg = (1 << p0.y) - 1, mb = (1 << p0.z) - 1;
    ep[3] = (ep[3] + ep[0]) & mr; ep[4] = (ep[4] + ep[1]) & mg; ep[5] = (ep[5] + ep[2]) & mb;
    if (parts) {
      ep[6]  = (ep[6]  + ep[0]) & mr; ep[7]  = (ep[7]  + ep[1]) & mg; ep[8]  = (ep[8]  + ep[2]) & mb;
      ep[9]  = (ep[9]  + ep[0]) & mr; ep[10] = (ep[10] + ep[1]) & mg; ep[11] = (ep[11] + ep[2]) & mb;
    }
    if (bSigned) {
      ep[3] = sign_extend(ep[3], p0.x); ep[4] = sign_extend(ep[4], p0.y); ep[5] = sign_extend(ep[5], p0.z);
      if (parts) {
        ep[6]  = sign_extend(ep[6],  p0.x); ep[7]  = sign_extend(ep[7],  p0.y); ep[8]  = sign_extend(ep[8],  p0.z);
        ep[9]  = sign_extend(ep[9],  p0.x); ep[10] = sign_extend(ep[10], p0.y); ep[11] = sign_extend(ep[11], p0.z);
      }
    }
  }
  uint iprec = k_bc6h_iprec[info_idx];
  uint fix1 = parts ? uint(k_f2[shape]) : 0u;
  ushort p2mask = parts ? k_p2[shape] : 0u;
  for (uint i = 0u; i < 16u; i++) {
    uint nb = (i == 0u || (parts && i == fix1)) ? (iprec - 1u) : iprec;
    uint idx = get_bits(lo, hi, pos, nb);
    uint reg = parts ? ((p2mask >> i) & 1u) : 0u;
    int w = parts ? int(k_w3[idx & 7u]) : int(k_w4[idx & 15u]);
    uint b0 = reg * 6u;
    int r1 = bc6h_unq(ep[b0 + 0u], p0.x, bSigned), r2 = bc6h_unq(ep[b0 + 3u], p0.x, bSigned);
    int g1 = bc6h_unq(ep[b0 + 1u], p0.y, bSigned), g2 = bc6h_unq(ep[b0 + 4u], p0.y, bSigned);
    int b1 = bc6h_unq(ep[b0 + 2u], p0.z, bSigned), b2 = bc6h_unq(ep[b0 + 5u], p0.z, bSigned);
    int fr = bc6h_finish((r1 * (64 - w) + r2 * w + 32) >> 6, bSigned);
    int fg = bc6h_finish((g1 * (64 - w) + g2 * w + 32) >> 6, bSigned);
    int fb = bc6h_finish((b1 * (64 - w) + b2 * w + 32) >> 6, bSigned);
    out[i] = ushort4(bc6h_to_f16(fr, bSigned), bc6h_to_f16(fg, bSigned), bc6h_to_f16(fb, bSigned), 0x3C00u);
  }
}

struct Bc7Mode {
  uchar parts, partbits, pbits, rotbits, idxmodebits, iprec, iprec2;
  uchar4 prec, prec_p;
};

constant Bc7Mode k_bc7[8] = {
  { 2, 4, 6, 0, 0, 3, 0, uchar4(4,4,4,0), uchar4(5,5,5,0) },
  { 1, 6, 2, 0, 0, 3, 0, uchar4(6,6,6,0), uchar4(7,7,7,0) },
  { 2, 6, 0, 0, 0, 2, 0, uchar4(5,5,5,0), uchar4(5,5,5,0) },
  { 1, 6, 4, 0, 0, 2, 0, uchar4(7,7,7,0), uchar4(8,8,8,0) },
  { 0, 0, 0, 2, 1, 2, 3, uchar4(5,5,5,6), uchar4(5,5,5,6) },
  { 0, 0, 0, 2, 0, 2, 2, uchar4(7,7,7,8), uchar4(7,7,7,8) },
  { 0, 0, 2, 0, 0, 4, 0, uchar4(7,7,7,7), uchar4(8,8,8,8) },
  { 1, 6, 4, 0, 0, 2, 0, uchar4(5,5,5,5), uchar4(6,6,6,6) },
};

static inline uint bc7_weight(uint prec, uint idx) {
  if (prec == 2u) return uint(k_w2[idx & 3u]);
  if (prec == 3u) return uint(k_w3[idx & 7u]);
  return uint(k_w4[idx & 15u]);
}

static inline void decode_bc7(ulong lo, ulong hi, thread uchar4 out[16]) {
  uint pos = 0u;
  uint mode = 0u;
  while (mode < 8u && !get_bits(lo, hi, pos, 1u)) mode++;
  if (mode >= 8u) {
    for (uint i = 0u; i < 16u; i++) out[i] = uchar4(0, 0, 0, 0);
    return;
  }
  Bc7Mode m = k_bc7[mode];
  uint shape = get_bits(lo, hi, pos, uint(m.partbits));
  uint rot = get_bits(lo, hi, pos, uint(m.rotbits));
  uint idxMode = get_bits(lo, hi, pos, uint(m.idxmodebits));
  uint n = (uint(m.parts) + 1u) * 2u;
  uint4 ep[6];
  for (uint i = 0u; i < n; i++) ep[i] = uint4(get_bits(lo, hi, pos, uint(m.prec.x)), 0u, 0u, 255u);
  for (uint i = 0u; i < n; i++) ep[i].y = get_bits(lo, hi, pos, uint(m.prec.y));
  for (uint i = 0u; i < n; i++) ep[i].z = get_bits(lo, hi, pos, uint(m.prec.z));
  if (m.prec.w > 0u) {
    for (uint i = 0u; i < n; i++) ep[i].w = get_bits(lo, hi, pos, uint(m.prec.w));
  }
  uint pb[6];
  for (uint i = 0u; i < uint(m.pbits); i++) pb[i] = get_bits(lo, hi, pos, 1u);
  for (uint i = 0u; i < n; i++) {
    uint pi = m.pbits ? ((i * uint(m.pbits)) / n) : 0u;
    if (m.prec_p.x > m.prec.x) ep[i].x = (ep[i].x << 1) | pb[pi];
    if (m.prec_p.y > m.prec.y) ep[i].y = (ep[i].y << 1) | pb[pi];
    if (m.prec_p.z > m.prec.z) ep[i].z = (ep[i].z << 1) | pb[pi];
    if (m.prec_p.w > m.prec.w) ep[i].w = (ep[i].w << 1) | pb[pi];
    for (uint ch = 0u; ch < 4u; ch++) {
      uint bits = uint(m.prec_p[ch]);
      if (bits == 0u) ep[i][ch] = 255u;
      else {
        uint v = ep[i][ch] << (8u - bits);
        ep[i][ch] = v | (v >> bits);
      }
    }
  }
  uint fix1 = (m.parts >= 1u) ? uint(k_f2[shape]) : 0u;
  uint fix2 = (m.parts == 2u) ? (uint(k_f3[shape]) >> 4) : 0u;
  if (m.parts == 2u) fix1 = uint(k_f3[shape]) & 15u;
  uchar w1[16], w2[16];
  for (uint i = 0u; i < 16u; i++) {
    bool anc = (i == 0u) || (m.parts >= 1u && i == fix1) || (m.parts == 2u && i == fix2);
    uint nb = anc ? (uint(m.iprec) - 1u) : uint(m.iprec);
    w1[i] = uchar(get_bits(lo, hi, pos, nb));
    w2[i] = 0u;
  }
  if (m.iprec2 > 0u) {
    for (uint i = 0u; i < 16u; i++) {
      uint nb = (i == 0u) ? (uint(m.iprec2) - 1u) : uint(m.iprec2);
      w2[i] = uchar(get_bits(lo, hi, pos, nb));
    }
  }
  uint p2mask = (m.parts == 1u) ? uint(k_p2[shape]) : 0u;
  uint p3mask = (m.parts == 2u) ? k_p3[shape] : 0u;
  for (uint i = 0u; i < 16u; i++) {
    uint reg = 0u;
    if (m.parts == 1u) reg = (p2mask >> i) & 1u;
    else if (m.parts == 2u) reg = (p3mask >> (i * 2u)) & 3u;
    uint4 e0 = ep[reg * 2u], e1 = ep[reg * 2u + 1u];
    uint ic = w1[i], pc = uint(m.iprec);
    uint ia = m.iprec2 ? w2[i] : w1[i], pa = m.iprec2 ? uint(m.iprec2) : uint(m.iprec);
    if (idxMode) {
      uint t = ic; ic = ia; ia = t;
      t = pc; pc = pa; pa = t;
    }
    uint wc = bc7_weight(pc, ic);
    uint wa = bc7_weight(pa, ia);
    uint r = ((64u - wc) * e0.x + wc * e1.x + 32u) >> 6;
    uint g = ((64u - wc) * e0.y + wc * e1.y + 32u) >> 6;
    uint b = ((64u - wc) * e0.z + wc * e1.z + 32u) >> 6;
    uint a = ((64u - wa) * e0.w + wa * e1.w + 32u) >> 6;
    if (rot == 1u) { uint t = r; r = a; a = t; }
    else if (rot == 2u) { uint t = g; g = a; a = t; }
    else if (rot == 3u) { uint t = b; b = a; a = t; }
    out[i] = uchar4(r, g, b, a);
  }
}

kernel void bc_decode(
    device const uchar *src [[buffer(0)]],
    device uchar *dst [[buffer(1)]],
    constant P &p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
  uint bw = (p.w + 3u) >> 2;
  uint bh = (p.h + 3u) >> 2;
  if (gid.x >= bw || gid.y >= bh) return;
  uint fmt = p.fmt;
  uint bsz = (fmt == 0x41u || fmt == 0x42u || fmt == 0x45u || fmt == 0x46u || fmt == 0x49u || fmt == 0x4Au) ? 8u : 16u;
  device const uchar *blk = src + p.soff + ulong(gid.z) * p.simg + ulong(gid.y) * p.srow + ulong(gid.x) * bsz;
  ulong doff_z = p.doff + ulong(gid.z) * p.dimg;
  uint bx = gid.x << 2;
  uint by = gid.y << 2;
  uint max_x = min(4u, p.w - bx);
  uint max_y = min(4u, p.h - by);

  if (fmt == 0x49u || fmt == 0x4Au) { // BC4U / BC4S -> R8Unorm / R8Snorm (1 B/px)
    ulong bits = ld48(blk + 2);
    for (uint ty = 0u; ty < max_y; ty++) {
      device uchar *row = dst + doff_z + ulong(by + ty) * p.drow + bx;
      for (uint tx = 0u; tx < max_x; tx++) {
        uint idx = uint((bits >> ((ty * 4u + tx) * 3u)) & 7ul);
        row[tx] = (fmt == 0x4Au) ? bc4_snorm_eval(char(blk[0]), char(blk[1]), idx) : bc4_unorm_eval(blk[0], blk[1], idx);
      }
    }
    return;
  }

  if (fmt == 0x4Bu || fmt == 0x4Cu) { // BC5U / BC5S -> RG8Unorm / RG8Snorm (2 B/px)
    ulong b0 = ld48(blk + 2);
    ulong b1 = ld48(blk + 10);
    bool sn = (fmt == 0x4Cu);
    for (uint ty = 0u; ty < max_y; ty++) {
      device uchar *row = dst + doff_z + ulong(by + ty) * p.drow + (bx << 1);
      for (uint tx = 0u; tx < max_x; tx++) {
        uint sh = (ty * 4u + tx) * 3u;
        uint i0 = uint((b0 >> sh) & 7ul);
        uint i1 = uint((b1 >> sh) & 7ul);
        uchar r = sn ? bc4_snorm_eval(char(blk[0]), char(blk[1]), i0) : bc4_unorm_eval(blk[0], blk[1], i0);
        uchar g = sn ? bc4_snorm_eval(char(blk[8]), char(blk[9]), i1) : bc4_unorm_eval(blk[8], blk[9], i1);
        row[tx * 2u + 0u] = r;
        row[tx * 2u + 1u] = g;
      }
    }
    return;
  }

  if (fmt == 0x4Fu || fmt == 0x50u) { // BC6H_S / BC6H_U -> RGBA16Float (8 B/px)
    ulong lo = ulong(ld32(blk)) | (ulong(ld32(blk + 4)) << 32);
    ulong hi = ulong(ld32(blk + 8)) | (ulong(ld32(blk + 12)) << 32);
    ushort4 px[16];
    decode_bc6h(lo, hi, fmt == 0x4Fu, px);
    for (uint ty = 0u; ty < max_y; ty++) {
      device ushort *row = (device ushort *)(dst + doff_z + ulong(by + ty) * p.drow + (bx << 3));
      for (uint tx = 0u; tx < max_x; tx++) {
        ushort4 c = px[ty * 4u + tx];
        row[tx * 4u + 0u] = c.x;
        row[tx * 4u + 1u] = c.y;
        row[tx * 4u + 2u] = c.z;
        row[tx * 4u + 3u] = c.w;
      }
    }
    return;
  }

  if (fmt == 0x4Du || fmt == 0x4Eu) { // BC7 / BC7_SRGB -> RGBA8Unorm / RGBA8Unorm_sRGB (4 B/px)
    ulong lo = ulong(ld32(blk)) | (ulong(ld32(blk + 4)) << 32);
    ulong hi = ulong(ld32(blk + 8)) | (ulong(ld32(blk + 12)) << 32);
    uchar4 px[16];
    decode_bc7(lo, hi, px);
    for (uint ty = 0u; ty < max_y; ty++) {
      device uchar *row = dst + doff_z + ulong(by + ty) * p.drow + (bx << 2);
      for (uint tx = 0u; tx < max_x; tx++) {
        uchar4 c = px[ty * 4u + tx];
        row[tx * 4u + 0u] = c.x;
        row[tx * 4u + 1u] = c.y;
        row[tx * 4u + 2u] = c.z;
        row[tx * 4u + 3u] = c.w;
      }
    }
    return;
  }

  // BC1 / BC2 / BC3 -> RGBA8Unorm / RGBA8Unorm_sRGB (4 B/px)
  bool is_bc1 = (fmt == 0x41u || fmt == 0x42u || fmt == 0x45u || fmt == 0x46u);
  bool punch = (fmt == 0x42u || fmt == 0x46u);
  device const uchar *cblk = is_bc1 ? blk : (blk + 8);
  uint c0 = ld16(cblk);
  uint c1 = ld16(cblk + 2);
  uint bits = ld32(cblk + 4);
  uchar4 pal[4];
  bc1_palette(c0, c1, is_bc1, punch, pal);
  ulong abits = (!is_bc1 && (fmt == 0x44u || fmt == 0x48u)) ? ld48(blk + 2) : 0ul;
  for (uint ty = 0u; ty < max_y; ty++) {
    device uchar *row = dst + doff_z + ulong(by + ty) * p.drow + (bx << 2);
    uint arow16 = (fmt == 0x43u || fmt == 0x47u) ? ld16(blk + ty * 2u) : 0u;
    for (uint tx = 0u; tx < max_x; tx++) {
      uint pidx = ty * 4u + tx;
      uchar4 c = pal[(bits >> (pidx * 2u)) & 3u];
      if (fmt == 0x43u || fmt == 0x47u) {
        uint a4 = (arow16 >> (tx * 4u)) & 15u;
        c.w = uchar((a4 << 4) | a4);
      } else if (fmt == 0x44u || fmt == 0x48u) {
        c.w = bc4_unorm_eval(blk[0], blk[1], uint((abits >> (pidx * 3u)) & 7ul));
      }
      row[tx * 4u + 0u] = c.x;
      row[tx * 4u + 1u] = c.y;
      row[tx * 4u + 2u] = c.z;
      row[tx * 4u + 3u] = c.w;
    }
  }
}
