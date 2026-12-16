// TSKY 2026/3/15

#include <complex>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cassert>
#include <cstring>

namespace hint
{
    using Float32 = float;
    using Float64 = double;
    using Complex32 = std::complex<Float32>;
    using Complex64 = std::complex<Float64>;

    constexpr Float64 HINT_PI = 3.141592653589793238462643;
    constexpr Float64 HINT_2PI = HINT_PI * 2;
    constexpr Float64 COS_PI_8 = 0.707106781186547524400844;

    constexpr size_t FFT_MAX_LEN = size_t(1) << 23;

    template <typename T>
    constexpr T int_floor2(T n)
    {
        constexpr int bits = sizeof(n) * 8;
        for (int i = 1; i < bits; i *= 2)
        {
            n |= (n >> i);
        }
        return (n >> 1) + 1;
    }

    template <typename T>
    constexpr T int_ceil2(T n)
    {
        constexpr int bits = sizeof(n) * 8;
        n--;
        for (int i = 1; i < bits; i *= 2)
        {
            n |= (n >> i);
        }
        return n + 1;
    }

    template <typename IntTy>
    constexpr bool is_2pow(IntTy n)
    {
        return n != 0 && (n & (n - 1)) == 0;
    }

    // 求整数的对数
    template <typename T>
    constexpr int hint_log2(T n)
    {
        constexpr int bits = sizeof(n) * 8;
        int l = -1, r = bits;
        while ((l + 1) != r)
        {
            int mid = (l + r) / 2;
            if ((T(1) << mid) > n)
            {
                r = mid;
            }
            else
            {
                l = mid;
            }
        }
        return l;
    }
    constexpr int hint_ctz(uint32_t x)
    {
        int r0 = 31;
        x &= (-x);
        if (x & 0x55555555)
        {
            r0 &= ~1;
        }
        if (x & 0x33333333)
        {
            r0 &= ~2;
        }
        if (x & 0x0F0F0F0F)
        {
            r0 &= ~4;
        }
        if (x & 0x00FF00FF)
        {
            r0 &= ~8;
        }
        if (x & 0x0000FFFF)
        {
            r0 &= ~16;
        }
        r0 += (x == 0);
        return r0;
    }

    constexpr int hint_ctz(uint64_t x)
    {
        int r0 = 63;
        x &= (-x);
        if (x & 0x5555555555555555)
        {
            r0 &= ~1; // -1
        }
        if (x & 0x3333333333333333)
        {
            r0 &= ~2; // -2
        }
        if (x & 0x0F0F0F0F0F0F0F0F)
        {
            r0 &= ~4; // -4
        }
        if (x & 0x00FF00FF00FF00FF)
        {
            r0 &= ~8; // -8
        }
        if (x & 0x0000FFFF0000FFFF)
        {
            r0 &= ~16; // -16
        }
        if (x & 0x00000000FFFFFFFF)
        {
            r0 &= ~32; // -32
        }
        r0 += (x == 0);
        return r0;
    }

    constexpr int hint_popcnt(uint32_t n)
    {
        constexpr uint32_t mask55 = 0x55555555;
        constexpr uint32_t mask33 = 0x33333333;
        constexpr uint32_t mask0f = 0x0f0f0f0f;
        constexpr uint32_t maskff = 0x00ff00ff;
        n = (n & mask55) + ((n >> 1) & mask55);
        n = (n & mask33) + ((n >> 2) & mask33);
        n = (n & mask0f) + ((n >> 4) & mask0f);
        n = (n & maskff) + ((n >> 8) & maskff);
        return uint16_t(n) + (n >> 16);
    }
    constexpr int hint_popcnt(uint64_t n)
    {
        constexpr uint64_t mask5555 = 0x5555555555555555;
        constexpr uint64_t mask3333 = 0x3333333333333333;
        constexpr uint64_t mask0f0f = 0x0f0f0f0f0f0f0f0f;
        constexpr uint64_t mask00ff = 0x00ff00ff00ff00ff;
        constexpr uint64_t maskffff = 0x0000ffff0000ffff;
        n = (n & mask5555) + ((n >> 1) & mask5555);
        n = (n & mask3333) + ((n >> 2) & mask3333);
        n = (n & mask0f0f) + ((n >> 4) & mask0f0f);
        n = (n & mask00ff) + ((n >> 8) & mask00ff);
        n = (n & maskffff) + ((n >> 16) & maskffff);
        return uint32_t(n) + (n >> 32);
    }

    constexpr uint32_t bitrev32(uint32_t n)
    {
        constexpr uint32_t mask55 = 0x55555555;
        constexpr uint32_t mask33 = 0x33333333;
        constexpr uint32_t mask0f = 0x0f0f0f0f;
        constexpr uint32_t maskff = 0x00ff00ff;
        n = ((n & mask55) << 1) | ((n >> 1) & mask55);
        n = ((n & mask33) << 2) | ((n >> 2) & mask33);
        n = ((n & mask0f) << 4) | ((n >> 4) & mask0f);
        n = ((n & maskff) << 8) | ((n >> 8) & maskff);
        return (n << 16) | (n >> 16);
    }
    constexpr uint32_t bitrev(uint32_t n, int len)
    {
        assert(len <= 32);
        return bitrev32(n) >> (32 - len);
    }

    template <typename T>
    void fill_zero(T *begin, T *end)
    {
        std::memset(begin, 0, (end - begin) * sizeof(T));
    }

    template <typename Float>
    struct Float2
    {
        Float x0, x1;
        using F2 = Float2;
        Float2() = default;
        constexpr Float2(Float x0, Float x1) : x0(x0), x1(x1) {}
        constexpr Float2(Float x) : x0(x), x1(x) {}
        constexpr F2 &operator+=(const F2 &rhs)
        {
            x0 += rhs.x0;
            x1 += rhs.x1;
            return *this;
        }
        constexpr F2 &operator-=(const F2 &rhs)
        {
            x0 -= rhs.x0;
            x1 -= rhs.x1;
            return *this;
        }
        constexpr F2 &operator*=(const F2 &rhs)
        {
            x0 *= rhs.x0;
            x1 *= rhs.x1;
            return *this;
        }
        friend constexpr F2 operator+(const F2 &lhs, const F2 &rhs)
        {
            return F2(lhs.x0 + rhs.x0, lhs.x1 + rhs.x1);
        }
        friend constexpr F2 operator-(const F2 &lhs, const F2 &rhs)
        {
            return F2(lhs.x0 - rhs.x0, lhs.x1 - rhs.x1);
        }
        friend constexpr F2 operator*(const F2 &lhs, const F2 &rhs)
        {
            return F2(lhs.x0 * rhs.x0, lhs.x1 * rhs.x1);
        }
        friend constexpr F2 operator*(const F2 &lhs, const Float &rhs)
        {
            return F2(lhs.x0 * rhs, lhs.x1 * rhs);
        }
        constexpr F2 reverse() const
        {
            return F2(x1, x0);
        }
        constexpr void set1(Float x)
        {
            x0 = x1 = x;
        }
        static constexpr F2 from1(Float x)
        {
            return F2(x, x);
        }
        static constexpr F2 fromMem(const Float *p)
        {
            return F2(p[0], p[1]);
        }
        void store(Float *p) const
        {
            p[0] = x0;
            p[1] = x1;
        }
    };

    template <typename Float>
    struct Complex2
    {
        using F2 = Float2<Float>;
        using C2 = Complex2;
        F2 real, imag;
        Complex2() = default;
        constexpr Complex2(F2 r, F2 i) : real(r), imag(i) {}
        constexpr Complex2(Float r, Float i) : real(F2::from1(r)), imag(F2::from1(i)) {}
        constexpr Complex2(Float x0, Float x1, Float x2, Float x3) : real(x0, x1), imag(x2, x3) {}

        constexpr C2 &operator+=(const C2 &rhs)
        {
            real += rhs.real;
            imag += rhs.imag;
            return *this;
        }
        constexpr C2 &operator-=(const C2 &rhs)
        {
            real -= rhs.real;
            imag -= rhs.imag;
            return *this;
        }
        constexpr C2 &operator*=(const C2 &rhs)
        {
            F2 r = real * rhs.real - imag * rhs.imag;
            F2 i = real * rhs.imag + imag * rhs.real;
            return *this = C2(r, i);
        }
        constexpr C2 &operator*=(const F2 &rhs)
        {
            return *this = C2(real * rhs, imag * rhs);
        }
        friend constexpr C2 operator+(const C2 &lhs, const C2 &rhs)
        {
            return C2(lhs.real + rhs.real, lhs.imag + rhs.imag);
        }
        friend constexpr C2 operator-(const C2 &lhs, const C2 &rhs)
        {
            return C2(lhs.real - rhs.real, lhs.imag - rhs.imag);
        }
        friend constexpr C2 operator*(const C2 &lhs, const F2 &rhs)
        {
            return C2(lhs.real * rhs, lhs.imag * rhs);
        }
        friend constexpr C2 operator*(const C2 &lhs, const Float &rhs)
        {
            return C2(lhs.real * rhs, lhs.imag * rhs);
        }
        constexpr C2 mul(const C2 &other) const
        {
            const F2 ii = imag * other.imag;
            const F2 ri = real * other.imag;
            const F2 r = real * other.real - ii;
            const F2 i = imag * other.real + ri;
            return C2(r, i);
        }
        constexpr C2 mulConj(const C2 &other) const
        {
            const F2 ii = imag * other.imag;
            const F2 ri = real * other.imag;
            const F2 r = real * other.real + ii;
            const F2 i = imag * other.real - ri;
            return C2(r, i);
        }
        constexpr C2 reverse() const
        {
            return C2(real.reverse(), imag.reverse());
        }
        constexpr void permute()
        {
            std::swap(real.x1, imag.x0);
        }
        void load(const Float *p)
        {
            real = F2::fromMem(p);
            imag = F2::fromMem(p + 2);
        }
        void store(Float *p) const
        {
            real.store(p);
            imag.store(p + 2);
        }
        void print() const
        {
            std::cout << '(' << real.x0 << ',' << imag.x0 << ") "
                      << '(' << real.x1 << ',' << imag.x1 << ")\n";
        }
    };

    // FFT与类FFT变换的命名空间
    namespace transform
    {

        template <typename T>
        inline void transform2(T &sum, T &diff)
        {
            T temp0 = sum, temp1 = diff;
            sum = temp0 + temp1;
            diff = temp0 - temp1;
        }

        template <typename T>
        inline void transform2(const T a, const T b, T &sum, T &diff)
        {
            sum = a + b;
            diff = a - b;
        }
        namespace fft
        {
            constexpr size_t FFT_MAX_LEN = size_t(1) << 23;

            template <typename Float>
            inline std::complex<Float> getOmega(size_t n, size_t index, Float factor = 1)
            {
                Float theta = -HINT_2PI * index / n;
                return std::polar<Float>(1, theta * factor);
            }
            // c1 = c1 * (i)
            // trans2(c0, c1)
            template <typename Float>
            inline void trans2MulI(Float &r0, Float &i0, Float &r1, Float &i1)
            {
                // (r1,i1) * (i) = (-i1,r1)
                // outr0 = r0 - i1
                // outi0 = i0 + r1
                // outr1 = r0 + i1
                // outi1 = i0 - r1
                auto temp = r1;
                r1 = r0 + i1;
                r0 = r0 - i1;
                i1 = i0 - temp;
                i0 = i0 + temp;
            }

            // c1 = c1 * (-i)
            // trans2(c0, c1)
            template <typename Float>
            inline void trans2MulNegI(Float &r0, Float &i0, Float &r1, Float &i1)
            {
                // (r1,i1) * (-i) = (i1,-r1)
                // outr0 = r0 + i1
                // outi0 = i0 - r1
                // outr1 = r0 - i1
                // outi1 = i0 + r1
                auto temp = r1;
                r1 = r0 - i1;
                r0 = r0 + i1;
                i1 = i0 + temp;
                i0 = i0 - temp;
            }
            template <typename Float>
            inline void difSplit(Float &r0, Float &i0, Float &r1, Float &i1, Float &r2, Float &i2, Float &r3, Float &i3)
            {
                transform2(r0, r2);
                transform2(i0, i2);
                transform2(r1, r3);
                transform2(i1, i3);
                trans2MulNegI(r2, i2, r3, i3);
            }
            template <typename Float>
            inline void iditSplit(Float &r0, Float &i0, Float &r1, Float &i1, Float &r2, Float &i2, Float &r3, Float &i3)
            {
                transform2(r2, r3);
                transform2(i2, i3);
                transform2(r0, r2);
                transform2(i0, i2);
                trans2MulI(r1, i1, r3, i3);
            }
            template <typename Float>
            inline void dif4(Float &r0, Float &i0, Float &r1, Float &i1, Float &r2, Float &i2, Float &r3, Float &i3)
            {
                difSplit(r0, i0, r1, i1, r2, i2, r3, i3);
                transform2(r0, r1);
                transform2(i0, i1);
            }
            template <typename Float>
            inline void idit4(Float &r0, Float &i0, Float &r1, Float &i1, Float &r2, Float &i2, Float &r3, Float &i3)
            {
                transform2(r0, r1);
                transform2(i0, i1);
                iditSplit(r0, i0, r1, i1, r2, i2, r3, i3);
            }
            // 不需要计算c3
            template <typename Float>
            inline void difSplitTrunc3(Float &r0, Float &i0, Float &r1, Float &i1, Float &r2, Float &i2, Float &r3, Float &i3)
            {
                transform2(r0, r2);
                transform2(i0, i2);
                transform2(r1, r3);
                transform2(i1, i3);

                r2 += i3;
                i2 -= r3;
            }
            // 不需要计算c0,c1
            template <typename Float>
            inline void difSplitTrunc01(Float &r0, Float &i0, Float &r1, Float &i1, Float &r2, Float &i2, Float &r3, Float &i3)
            {
                r2 = r0 - r2;
                i2 = i0 - i2;
                r3 = r1 - r3;
                i3 = i1 - i3;
                trans2MulNegI(r2, i2, r3, i3);
            }
            // 不需要计算c0,c1,c2
            template <typename Float>
            inline void difSplitTrunc012(Float &r0, Float &i0, Float &r1, Float &i1, Float &r2, Float &i2, Float &r3, Float &i3)
            {
                Float dr2 = r0 - r2, di2 = i0 - i2;
                Float dr3 = r1 - r3, di3 = i1 - i3;
                r3 = dr2 - di3;
                i3 = di2 + dr3;
            }
            // 不需要计算c2,c3
            template <typename Float>
            inline void difSplitTrunc23(Float &r0, Float &i0, Float &r1, Float &i1, Float &r2, Float &i2, Float &r3, Float &i3)
            {
                transform2(r0, r2);
                transform2(i0, i2);
                transform2(r1, r3);
                transform2(i1, i3);
            }

            template <typename Float>
            inline void iditSplitTrunc3(Float &r0, Float &i0, Float &r1, Float &i1, Float &r2, Float &i2, Float &r3, Float &i3)
            {
                transform2(r2, r3);
                transform2(i2, i3);
                transform2(r0, r2);
                transform2(i0, i2);
                r1 += i3;
                i1 -= r3;
            }

            template <typename Float, int DIV>
            struct FFTTable
            {
                using C2 = Complex2<Float>;
                FFTTable(int factor_in) : factor(factor_in), table(8)
                {
                    size_t len = table.size(), rank = len * DIV / 4;
                    auto it = getBegin(rank);
                    Float theta = -HINT_2PI * factor / rank;
                    table[4] = 1, table[6] = 0;
                    table[5] = std::cos(theta), table[7] = std::sin(theta);
                }
                void expandLog(int log_len)
                {
                    expand(size_t(1) << log_len);
                }
                void expand(size_t fft_len)
                {
                    size_t cur_len = table.size() * DIV / 4;
                    if (fft_len <= cur_len)
                    {
                        return;
                    }
                    size_t new_len = fft_len * 4 / DIV;
                    table.resize(new_len);
                    for (size_t rank = cur_len * 2; rank <= fft_len; rank *= 2)
                    {
                        auto it = getBegin(rank), last_it = getBegin(rank / 2);
                        Float theta = -HINT_2PI * factor / rank;
                        C2 unit(std::cos(theta), std::sin(theta));
                        size_t len = rank * 2 / DIV;
                        for (auto end = it + len; it < end; it += 8, last_it += 4)
                        {
                            C2 omega0, omega1;
                            omega0.load(last_it);
                            omega1 = omega0.mul(unit);
                            std::swap(omega0.real.x1, omega1.real.x0);
                            std::swap(omega0.imag.x1, omega1.imag.x0);
                            omega0.store(it);
                            omega1.store(it + 4);
                        }
                    }
                }
                constexpr const Float *getBegin(size_t rank) const
                {
                    return &table[rank * 2 / DIV];
                }
                constexpr Float *getBegin(size_t rank)
                {
                    return &table[rank * 2 / DIV];
                }
                std::vector<Float> table;
                int factor;
            };

            template <typename Float>
            class FFT
            {
                using Table = FFTTable<Float, 4>;
                using F2 = Float2<Float>;
                using C2 = Complex2<Float>;

            public:
                FFT() : table1(1), table3(3) {}
                void expand(size_t float_len)
                {
                    table1.expand(float_len / 2);
                    table3.expand(float_len / 2);
                }
                const C2 *getTable1(size_t rank) const
                {
                    return reinterpret_cast<const C2 *>(table1.getBegin(rank));
                }
                const C2 *getTable3(size_t rank) const
                {
                    return reinterpret_cast<const C2 *>(table3.getBegin(rank));
                }
                template <bool RIRI_IN = false>
                void dif(Float inout[], size_t float_len)
                {
                    if (float_len <= 8)
                    {
                        difSmall<RIRI_IN>(inout, float_len);
                        return;
                    }
                    expand(float_len);
                    size_t stride = float_len / 16;
                    auto tp1 = this->getTable1(float_len / 2), tp3 = this->getTable3(float_len / 2);
                    auto it0 = reinterpret_cast<C2 *>(inout), it1 = it0 + stride, it2 = it1 + stride, it3 = it2 + stride;
                    for (auto end = it1; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                    {
                        C2 c0 = it0[0], c1 = it1[0], c2 = it2[0], c3 = it3[0];
                        if (RIRI_IN)
                        {
                            c0.permute(), c1.permute(), c2.permute(), c3.permute();
                        }
                        difSplit(c0.real, c0.imag, c1.real, c1.imag, c2.real, c2.imag, c3.real, c3.imag);
                        it0[0] = c0, it1[0] = c1, it2[0] = c2.mul(tp1[0]), it3[0] = c3.mul(tp3[0]);
                    }
                    stride *= 4;
                    dif(inout, stride * 2);
                    dif(inout + stride * 2, stride);
                    dif(inout + stride * 3, stride);
                }
                template <bool RIRI_OUT = false>
                void idit(Float inout[], size_t float_len)
                {
                    if (float_len <= 8)
                    {
                        iditSmall<RIRI_OUT>(inout, float_len);
                        return;
                    }
                    expand(float_len);
                    size_t stride = float_len / 4;
                    idit(inout, stride * 2);
                    idit(inout + stride * 2, stride);
                    idit(inout + stride * 3, stride);
                    stride /= 4;
                    auto tp1 = this->getTable1(float_len / 2), tp3 = this->getTable3(float_len / 2);
                    auto it0 = reinterpret_cast<C2 *>(inout), it1 = it0 + stride, it2 = it1 + stride, it3 = it2 + stride;
                    for (auto end = it1; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                    {
                        C2 c0 = it0[0], c1 = it1[0], c2 = it2[0].mulConj(tp1[0]), c3 = it3[0].mulConj(tp3[0]);
                        iditSplit(c0.real, c0.imag, c1.real, c1.imag, c2.real, c2.imag, c3.real, c3.imag);
                        if (RIRI_OUT)
                        {
                            c0.permute(), c1.permute(), c2.permute(), c3.permute();
                        }
                        it0[0] = c0, it1[0] = c1, it2[0] = c2, it3[0] = c3;
                    }
                }
                void difTruncate(Float inout[], size_t float_len, size_t valid_len)
                {
                    assert(valid_len <= float_len);
                    if (float_len <= 8 || float_len == valid_len)
                    {
                        dif(inout, float_len);
                        return;
                    }
                    expand(float_len);
                    size_t stride = float_len / 16;
                    auto it0 = reinterpret_cast<C2 *>(inout), it1 = it0 + stride, it2 = it1 + stride, it3 = it2 + stride;
                    auto tp1 = this->getTable1(float_len / 2), tp3 = this->getTable3(float_len / 2);
                    stride = float_len / 4;
                    if (valid_len > stride * 3)
                    {
                        for (auto end = it1; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0], c3 = it3[0];
                            difSplit(c0.real, c0.imag, c1.real, c1.imag, c2.real, c2.imag, c3.real, c3.imag);
                            it0[0] = c0, it1[0] = c1, it2[0] = c2.mul(tp1[0]), it3[0] = c3.mul(tp3[0]);
                        }
                        dif(inout, stride * 2);
                        dif(inout + stride * 2, stride);
                        difTruncate(inout + stride * 3, stride, valid_len - stride * 3);
                    }
                    else if (valid_len > stride * 2)
                    {
                        for (auto end = it1; it0 < end; it0++, it1++, it2++, it3++, tp1++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0], c3 = it3[0];
                            difSplitTrunc3(c0.real, c0.imag, c1.real, c1.imag, c2.real, c2.imag, c3.real, c3.imag);
                            it0[0] = c0, it1[0] = c1, it2[0] = c2.mul(tp1[0]);
                        }
                        dif(inout, stride * 2);
                        difTruncate(inout + stride * 2, stride, valid_len - stride * 2);
                    }
                    else
                    {
                        for (auto end = it1; it0 < end; it0++, it1++, it2++, it3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0], c3 = it3[0];
                            difSplitTrunc23(c0.real, c0.imag, c1.real, c1.imag, c2.real, c2.imag, c3.real, c3.imag);
                            it0[0] = c0, it1[0] = c1;
                        }
                        difTruncate(inout, stride * 2, valid_len);
                    }
                }
                // 保留尾部valid_len长度的频域数据
                void difTruncateTail(Float inout[], size_t float_len, size_t valid_len)
                {
                    assert(valid_len <= float_len);
                    if (float_len <= 8 || float_len == valid_len)
                    {
                        dif(inout, float_len);
                        return;
                    }
                    expand(float_len);
                    size_t stride = float_len / 16;
                    auto it0 = reinterpret_cast<C2 *>(inout), it1 = it0 + stride, it2 = it1 + stride, it3 = it2 + stride;
                    auto tp1 = this->getTable1(float_len / 2), tp3 = this->getTable3(float_len / 2);
                    stride = float_len / 4;
                    if (valid_len > stride * 2)
                    {
                        for (auto end = it1; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0], c3 = it3[0];
                            difSplit(c0.real, c0.imag, c1.real, c1.imag, c2.real, c2.imag, c3.real, c3.imag);
                            it0[0] = c0, it1[0] = c1, it2[0] = c2.mul(tp1[0]), it3[0] = c3.mul(tp3[0]);
                        }
                        difTruncateTail(inout, stride * 2, valid_len - stride * 2);
                        dif(inout + stride * 2, stride);
                        dif(inout + stride * 3, stride);
                    }
                    else if (valid_len > stride)
                    {
                        for (auto end = it1; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0], c3 = it3[0];
                            difSplitTrunc01(c0.real, c0.imag, c1.real, c1.imag, c2.real, c2.imag, c3.real, c3.imag);
                            it2[0] = c2.mul(tp1[0]), it3[0] = c3.mul(tp3[0]);
                        }
                        difTruncateTail(inout + stride * 2, stride, valid_len - stride);
                        dif(inout + stride * 3, stride);
                    }
                    else
                    {
                        for (auto end = it1; it0 < end; it0++, it1++, it2++, it3++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0], c3 = it3[0];
                            difSplitTrunc012(c0.real, c0.imag, c1.real, c1.imag, c2.real, c2.imag, c3.real, c3.imag);
                            it3[0] = c3.mul(tp3[0]);
                        }
                        difTruncateTail(inout + stride * 3, stride, valid_len);
                    }
                }
                // 已知频域长度为valid_len，时域[valid_len, float_len)部分已知，进行逆变换，求[0, valid_len)部分的时域
                void iditTruncate(Float inout[], size_t float_len, size_t valid_len)
                {
                    assert(valid_len <= float_len);
                    assert(valid_len % 4 == 0);
                    if (valid_len == 0)
                    {
                        return;
                    }
                    if (float_len == valid_len)
                    {
                        idit(inout, float_len);
                        return;
                    }
                    if (float_len == 8) // valid_len == 4 基例
                    {
                        transform2(inout[0], inout[1]);
                        transform2(inout[2], inout[3]);
                        auto inout_v = reinterpret_cast<C2 *>(inout);
                        inout_v[0] = inout_v[0] + inout_v[0] - inout_v[1];
                        return;
                    }
                    expand(float_len);
                    const size_t stride_f = float_len / 4, stride_v = stride_f / 4;
                    auto tp1 = this->getTable1(float_len / 2), tp3 = this->getTable3(float_len / 2);
                    auto inout_v = reinterpret_cast<C2 *>(inout);
                    // 上一层
                    // x0,x1,x2,x3
                    // 当前层
                    // y0 = x0 + (x2conj(w1) + x3conj(w3))
                    // y1 = x1 + (x2conj(w2) - x3conj(w1))j
                    // y2 = x0 - (x2conj(w1) + x3conj(w3))
                    // y3 = x1 - (x2conj(w2) - x3conj(w1))j
                    constexpr F2 HALF = F2(0.5), QUARTER = F2(0.25);
                    if (valid_len > stride_f * 3)
                    {
                        idit(inout, stride_f * 2);
                        idit(inout + stride_f * 2, stride_f);
                        const size_t shift = valid_len - stride_f * 3;
                        auto it0 = reinterpret_cast<C2 *>(inout + shift), it1 = it0 + stride_v, it2 = it1 + stride_v, it3 = it2 + stride_v;
                        tp1 += shift / 4, tp3 += shift / 4;
                        // 此时it0, it1, it2的上一层数据已知，it3的当前层数据已知
                        for (auto end = inout_v + stride_v; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0].mulConj(tp1[0]), c3 = it3[0];
                            c3 = c1 - c3, it1[0] = c1 + c3;
                            c3 = C2(c2.real - c3.imag, c2.imag + c3.real), c2 = c2 + c3;
                            it0[0] = c0 + c2, it2[0] = c0 - c2, it3[0] = c3.mul(tp3[0]);
                        }
                        iditTruncate(inout + stride_f * 3, stride_f, shift);
                        it0 -= stride_v, it1 -= stride_v, it2 -= stride_v, it3 -= stride_v, tp1 -= stride_v, tp3 -= stride_v;
                        for (auto end = it0 + shift / 4; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0].mulConj(tp1[0]), c3 = it3[0].mulConj(tp3[0]);
                            iditSplit(c0.real, c0.imag, c1.real, c1.imag, c2.real, c2.imag, c3.real, c3.imag);
                            it0[0] = c0, it1[0] = c1, it2[0] = c2, it3[0] = c3;
                        }
                    }
                    else if (valid_len > stride_f * 2)
                    {
                        idit(inout, stride_f * 2);
                        const size_t shift = valid_len - stride_f * 2;
                        auto it0 = reinterpret_cast<C2 *>(inout + shift), it1 = it0 + stride_v, it2 = it1 + stride_v, it3 = it2 + stride_v;
                        tp1 += shift / 4, tp3 += shift / 4;
                        // 此时it0, it1的上一层数据已知，it2，it3的当前层数据已知
                        for (auto end = inout_v + stride_v; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0], c3 = it3[0];
                            c2 = c0 - c2, c3 = c1 - c3;
                            it0[0] = c0 + c2, it1[0] = c1 + c3;
                            c2 = C2(c2.real + c3.imag, c2.imag - c3.real);
                            it2[0] = c2.mul(tp1[0]) * HALF;
                        }
                        iditTruncate(inout + stride_f * 2, stride_f, shift);
                        it0 -= stride_v, it1 -= stride_v, it2 -= stride_v, it3 -= stride_v, tp1 -= stride_v, tp3 -= stride_v;
                        // 此时it0, it1, it2的上一层数据已知，it3的当前层数据已知
                        for (auto end = it0 + shift / 4; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0].mulConj(tp1[0]), c3 = it3[0];
                            c3 = c1 - c3, it1[0] = c1 + c3;
                            c3 = C2(c2.real - c3.imag, c2.imag + c3.real), c2 = c2 + c3;
                            it0[0] = c0 + c2, it2[0] = c0 - c2;
                        }
                    }
                    else if (valid_len > stride_f)
                    {
                        const size_t shift = valid_len - stride_f;
                        auto it0 = reinterpret_cast<C2 *>(inout + shift), it1 = it0 + stride_v, it2 = it1 + stride_v, it3 = it2 + stride_v;
                        tp1 += shift / 4, tp3 += shift / 4;
                        // 此时it0的上一层数据已知，it1，it2，it3的当前层数据已知
                        for (auto end = inout_v + stride_v; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c1 = it1[0], c3 = it3[0];
                            it1[0] = (c1 + c3) * HALF;
                        }
                        iditTruncate(inout, stride_f * 2, valid_len);
                        it0 -= stride_v, it1 -= stride_v, it2 -= stride_v, it3 -= stride_v, tp1 -= stride_v, tp3 -= stride_v;
                        // 此时it0, it1的上一层数据已知，it2，it3的当前层数据已知
                        for (auto end = it0 + shift / 4; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0], c3 = it3[0];
                            it0[0] = c0 + c0 - c2, it1[0] = c1 + c1 - c3;
                        }
                        // 补全 it0 在 [shift / 4, stride_v) 上的恢复
                        for (auto end = inout_v + stride_v; it0 < end; it0++, it2++)
                        {
                            C2 c0 = it0[0], c2 = it2[0];
                            it0[0] = c0 + c0 - c2;
                        }
                    }
                    else
                    {
                        const size_t shift = valid_len;
                        auto it0 = reinterpret_cast<C2 *>(inout + shift), it1 = it0 + stride_v, it2 = it1 + stride_v, it3 = it2 + stride_v;
                        tp1 += shift / 4, tp3 += shift / 4;
                        // 此时上一层数据未知，it0，it1，it2，it3的当前层数据已知，此处用基4算法
                        for (auto end = inout_v + stride_v; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0], c3 = it3[0];
                            c0 = c0 + c2, c1 = c1 + c3, c0 = c0 + c1;
                            it0[0] = c0 * QUARTER;
                        }
                        iditTruncate(inout, stride_f, shift);
                        it0 -= stride_v, it1 -= stride_v, it2 -= stride_v, it3 -= stride_v, tp1 -= stride_v, tp3 -= stride_v;
                        // 此时it0的上一层数据已知，it1，it2，it3的当前层数据已知
                        for (auto end = it0 + shift / 4; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0], c3 = it3[0];
                            c0 = c0 + c0, c0 = c0 + c0;
                            c1 = c1 + c3;
                            it0[0] = c0 - c2 - c1;
                        }
                    }
                }
                // 给定输入有效长度 <= valid_len（[valid_len, float_len) 默认为 0，不读取该区间），
                // 输出长度为 valid_len 的频域信号，fft 阶数为 float_len / 2
                template <bool RIRI_IN = false>
                void difTruncateTop(Float inout[], size_t float_len, size_t valid_len)
                {
                    assert(valid_len <= float_len);
                    assert(valid_len > float_len / 2);
                    assert(valid_len % 4 == 0);
                    if (float_len <= 8 || float_len == valid_len)
                    {
                        dif<RIRI_IN>(inout, float_len);
                        return;
                    }
                    expand(float_len);
                    const size_t stride_f = float_len / 4, stride_v = stride_f / 4;
                    auto inout_v = reinterpret_cast<C2 *>(inout);
                    auto it0 = inout_v, it1 = it0 + stride_v, it2 = it1 + stride_v, it3 = it2 + stride_v;
                    auto tp1 = this->getTable1(float_len / 2), tp3 = this->getTable3(float_len / 2);

                    if (valid_len > stride_f * 3)
                    {
                        const size_t shift = valid_len - stride_f * 3;
                        // [0, shift/4): c0, c1, c2, c3 均非零
                        for (auto end = inout_v + shift / 4; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0], c3 = it3[0];
                            if (RIRI_IN)
                            {
                                c0.permute(), c1.permute(), c2.permute(), c3.permute();
                            }
                            difSplit(c0.real, c0.imag, c1.real, c1.imag, c2.real, c2.imag, c3.real, c3.imag);
                            it0[0] = c0, it1[0] = c1, it2[0] = c2.mul(tp1[0]), it3[0] = c3.mul(tp3[0]);
                        }
                        // [shift/4, stride_v): c3 == 0，跳过 it3 读取与 transform2(c1, c3)
                        for (auto end = inout_v + stride_v; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0];
                            if (RIRI_IN)
                            {
                                c0.permute(), c1.permute(), c2.permute();
                                it1[0] = c1;
                            }
                            transform2(c0, c2);
                            C2 c3 = c1;
                            trans2MulNegI(c2.real, c2.imag, c3.real, c3.imag);
                            it0[0] = c0, it2[0] = c2.mul(tp1[0]), it3[0] = c3.mul(tp3[0]);
                        }
                        dif(inout, stride_f * 2);
                        dif(inout + stride_f * 2, stride_f);
                        difTruncate(inout + stride_f * 3, stride_f, shift);
                    }
                    else
                    {
                        const size_t shift = valid_len - stride_f * 2;
                        // [0, shift/4): c0, c1, c2 非零，c3 == 0（全程不碰 it3 和 tp3）
                        for (auto end = inout_v + shift / 4; it0 < end; it0++, it1++, it2++, tp1++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0];
                            if (RIRI_IN)
                            {
                                c0.permute(), c1.permute(), c2.permute();
                                it1[0] = c1;
                            }
                            transform2(c0, c2);
                            c2.real += c1.imag;
                            c2.imag -= c1.real;
                            it0[0] = c0, it2[0] = c2.mul(tp1[0]);
                        }
                        // [shift/4, stride_v): c2 == 0 且 c3 == 0（不读取 it2/it3，省去 transform2）
                        for (auto end = inout_v + stride_v; it0 < end; it0++, it1++, it2++, tp1++)
                        {
                            C2 c0 = it0[0], c1 = it1[0];
                            if (RIRI_IN)
                            {
                                c0.permute(), c1.permute();
                                it0[0] = c0, it1[0] = c1;
                            }
                            C2 c2(c0.real + c1.imag, c0.imag - c1.real);
                            it2[0] = c2.mul(tp1[0]);
                        }
                        dif(inout, stride_f * 2);
                        difTruncate(inout + stride_f * 2, stride_f, shift);
                    }
                }
                // 给定输入有效长度 <= valid_len（[valid_len, float_len) 默认为 0，不读取该区间），
                // 输出有效频域范围：
                //   valid_len <= float_len * 3 / 4: [0, valid_len) 以及 [float_len - (valid_len - float_len / 2), float_len)
                //   valid_len >  float_len * 3 / 4: [0, float_len)
                template <bool RIRI_IN = false>
                void difTruncateRealTop(Float inout[], size_t float_len, size_t valid_len)
                {
                    assert(valid_len <= float_len);
                    assert(valid_len > float_len / 2);
                    assert(valid_len % 4 == 0);
                    if (float_len <= 8 || float_len == valid_len)
                    {
                        dif<RIRI_IN>(inout, float_len);
                        return;
                    }
                    expand(float_len);
                    const size_t stride_f = float_len / 4, stride_v = stride_f / 4;
                    auto inout_v = reinterpret_cast<C2 *>(inout);
                    auto it0 = inout_v, it1 = it0 + stride_v, it2 = it1 + stride_v, it3 = it2 + stride_v;
                    auto tp1 = this->getTable1(float_len / 2), tp3 = this->getTable3(float_len / 2);

                    if (valid_len > stride_f * 3)
                    {
                        const size_t shift = valid_len - stride_f * 3;
                        // [0, shift/4): c0, c1, c2, c3 均非零
                        for (auto end = inout_v + shift / 4; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0], c3 = it3[0];
                            if (RIRI_IN)
                            {
                                c0.permute(), c1.permute(), c2.permute(), c3.permute();
                            }
                            difSplit(c0.real, c0.imag, c1.real, c1.imag, c2.real, c2.imag, c3.real, c3.imag);
                            it0[0] = c0, it1[0] = c1, it2[0] = c2.mul(tp1[0]), it3[0] = c3.mul(tp3[0]);
                        }
                        // [shift/4, stride_v): c3 == 0，不读取 it3
                        for (auto end = inout_v + stride_v; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0];
                            if (RIRI_IN)
                            {
                                c0.permute(), c1.permute(), c2.permute();
                                it1[0] = c1;
                            }
                            transform2(c0, c2);
                            C2 c3 = c1;
                            trans2MulNegI(c2.real, c2.imag, c3.real, c3.imag);
                            it0[0] = c0, it2[0] = c2.mul(tp1[0]), it3[0] = c3.mul(tp3[0]);
                        }
                        // Q2 全段都需要与 Q3 配对，因此 Q2 与 Q3 均完整计算
                        dif(inout, stride_f * 2);
                        dif(inout + stride_f * 2, stride_f);
                        dif(inout + stride_f * 3, stride_f);
                    }
                    else
                    {
                        const size_t shift = valid_len - stride_f * 2;
                        // [0, shift/4): c0, c1, c2 非零，c3 == 0（不读取 it3，但需写出 it3 供 Q3 尾部截断）
                        for (auto end = inout_v + shift / 4; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0];
                            if (RIRI_IN)
                            {
                                c0.permute(), c1.permute(), c2.permute();
                                it1[0] = c1;
                            }
                            transform2(c0, c2);
                            C2 c3 = c1;
                            trans2MulNegI(c2.real, c2.imag, c3.real, c3.imag);
                            it0[0] = c0, it2[0] = c2.mul(tp1[0]), it3[0] = c3.mul(tp3[0]);
                        }
                        // [shift/4, stride_v): c2 == 0 且 c3 == 0（不读取 it2、it3，省去前半加减法）
                        for (auto end = inout_v + stride_v; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0];
                            if (RIRI_IN)
                            {
                                c0.permute(), c1.permute();
                                it0[0] = c0, it1[0] = c1;
                            }
                            C2 c2 = c0, c3 = c1;
                            trans2MulNegI(c2.real, c2.imag, c3.real, c3.imag);
                            it2[0] = c2.mul(tp1[0]), it3[0] = c3.mul(tp3[0]);
                        }
                        dif(inout, stride_f * 2);
                        difTruncate(inout + stride_f * 2, stride_f, shift);
                        difTruncateTail(inout + stride_f * 3, stride_f, shift);
                    }
                }

                // 已知频域长度为 valid_len，时域 [valid_len, float_len) 部分为 0（不读取该区间），
                // 进行逆变换，求 [0, valid_len) 部分的时域
                template <bool RIRI_OUT = false>
                void iditTruncateTop(Float inout[], size_t float_len, size_t valid_len)
                {
                    assert(valid_len <= float_len);
                    assert(valid_len > float_len / 2);
                    assert(valid_len % 4 == 0);
                    if (valid_len == 0)
                    {
                        return;
                    }
                    if (float_len == valid_len)
                    {
                        idit<RIRI_OUT>(inout, float_len);
                        return;
                    }
                    expand(float_len);
                    const size_t stride_f = float_len / 4, stride_v = stride_f / 4;
                    auto tp1 = this->getTable1(float_len / 2), tp3 = this->getTable3(float_len / 2);
                    auto inout_v = reinterpret_cast<C2 *>(inout);
                    constexpr F2 HALF = F2(0.5);

                    if (valid_len > stride_f * 3)
                    {
                        idit(inout, stride_f * 2);
                        idit(inout + stride_f * 2, stride_f);
                        const size_t shift = valid_len - stride_f * 3;
                        auto it0 = reinterpret_cast<C2 *>(inout + shift), it1 = it0 + stride_v, it2 = it1 + stride_v, it3 = it2 + stride_v;
                        tp1 += shift / 4, tp3 += shift / 4;
                        // it0, it1, it2 上一层已知，it3 当前层为 0（不读取 it3）
                        for (auto end = inout_v + stride_v; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0].mulConj(tp1[0]);
                            C2 c3(c2.real - c1.imag, c2.imag + c1.real);
                            c2 += c3;
                            c1 += c1;
                            transform2(c0, c2);
                            if (RIRI_OUT)
                            {
                                c0.permute(), c1.permute(), c2.permute();
                            }
                            it0[0] = c0, it1[0] = c1, it2[0] = c2, it3[0] = c3.mul(tp3[0]);
                        }
                        iditTruncate(inout + stride_f * 3, stride_f, shift);
                        it0 -= stride_v, it1 -= stride_v, it2 -= stride_v, it3 -= stride_v, tp1 -= stride_v, tp3 -= stride_v;
                        for (auto end = it0 + shift / 4; it0 < end; it0++, it1++, it2++, it3++, tp1++, tp3++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0].mulConj(tp1[0]), c3 = it3[0].mulConj(tp3[0]);
                            iditSplit(c0.real, c0.imag, c1.real, c1.imag, c2.real, c2.imag, c3.real, c3.imag);
                            if (RIRI_OUT)
                            {
                                c0.permute(), c1.permute(), c2.permute(), c3.permute();
                            }
                            it0[0] = c0, it1[0] = c1, it2[0] = c2, it3[0] = c3;
                        }
                    }
                    else
                    {
                        idit(inout, stride_f * 2);
                        const size_t shift = valid_len - stride_f * 2;
                        auto it0 = reinterpret_cast<C2 *>(inout + shift), it1 = it0 + stride_v, it2 = it1 + stride_v;
                        tp1 += shift / 4;
                        // it0, it1 上一层已知，it2, it3 当前层均为 0（全程不碰 it3 和 tp3）
                        for (auto end = inout_v + stride_v; it0 < end; it0++, it1++, it2++, tp1++)
                        {
                            C2 c0 = it0[0], c1 = it1[0];
                            C2 c2(c0.real + c1.imag, c0.imag - c1.real);
                            c0 += c0, c1 += c1;
                            if (RIRI_OUT)
                            {
                                c0.permute(), c1.permute();
                            }
                            it0[0] = c0, it1[0] = c1, it2[0] = c2.mul(tp1[0]) * HALF;
                        }
                        iditTruncate(inout + stride_f * 2, stride_f, shift);
                        it0 -= stride_v, it1 -= stride_v, it2 -= stride_v, tp1 -= stride_v;
                        // it0, it1, it2 上一层已知，it3 当前层为 0
                        for (auto end = it0 + shift / 4; it0 < end; it0++, it1++, it2++, tp1++)
                        {
                            C2 c0 = it0[0], c1 = it1[0], c2 = it2[0].mulConj(tp1[0]);
                            C2 c3(c2.real - c1.imag, c2.imag + c1.real);
                            c2 += c3;
                            c1 += c1;
                            transform2(c0, c2);
                            if (RIRI_OUT)
                            {
                                c0.permute(), c1.permute(), c2.permute();
                            }
                            it0[0] = c0, it1[0] = c1, it2[0] = c2;
                        }
                    }
                }

                template <bool RIRI_IN = false>
                void difSmall(Float inout[], size_t float_len)
                {
                    if (float_len <= 2)
                    {
                        return;
                    }
                    if (float_len == 4) // 2
                    {
                        if (RIRI_IN)
                        {
                            std::swap(inout[1], inout[2]);
                        }
                        transform2(inout[0], inout[1]);
                        transform2(inout[2], inout[3]);
                    }
                    else // 4
                    {
                        if (RIRI_IN)
                        {
                            std::swap(inout[1], inout[2]);
                            std::swap(inout[5], inout[6]);
                        }
                        Float r0 = inout[0], r1 = inout[1], i0 = inout[2], i1 = inout[3];
                        Float r2 = inout[4], r3 = inout[5], i2 = inout[6], i3 = inout[7];
                        difSplit(r0, i0, r1, i1, r2, i2, r3, i3);
                        transform2(r0, r1);
                        transform2(i0, i1);
                        inout[0] = r0, inout[1] = r1, inout[2] = i0, inout[3] = i1;
                        inout[4] = r2, inout[5] = r3, inout[6] = i2, inout[7] = i3;
                    }
                }
                template <bool RIRI_OUT = false>
                void iditSmall(Float inout[], size_t float_len)
                {
                    if (float_len <= 2)
                    {
                        return;
                    }
                    if (float_len == 4) // 2
                    {
                        transform2(inout[0], inout[1]);
                        transform2(inout[2], inout[3]);
                        if (RIRI_OUT)
                        {
                            std::swap(inout[1], inout[2]);
                        }
                    }
                    else // 4
                    {
                        Float r0 = inout[0], r1 = inout[1], i0 = inout[2], i1 = inout[3];
                        Float r2 = inout[4], r3 = inout[5], i2 = inout[6], i3 = inout[7];
                        transform2(r0, r1);
                        transform2(i0, i1);
                        iditSplit(r0, i0, r1, i1, r2, i2, r3, i3);
                        inout[0] = r0, inout[1] = r1, inout[2] = i0, inout[3] = i1;
                        inout[4] = r2, inout[5] = r3, inout[6] = i2, inout[7] = i3;
                        if (RIRI_OUT)
                        {
                            std::swap(inout[1], inout[2]);
                            std::swap(inout[5], inout[6]);
                        }
                    }
                }

            private:
                Table table1, table3;
            };

            template <typename Float>
            class BinRevTableC2HP
            {
            public:
                using C1 = std::complex<Float>;
                using C2 = Complex2<Float>;
                static constexpr int MAX_LOG_LEN = 32, LOG_BLOCK = 1, BLOCK = 1 << LOG_BLOCK;
                static constexpr size_t MAX_LEN = size_t(1) << MAX_LOG_LEN;

                BinRevTableC2HP(int log_max_iter_in, int log_fft_len_in)
                    : index(0), pop(0), log_max_iter(log_max_iter_in), log_fft_len(log_fft_len_in)
                {
                    assert(log_max_iter <= log_fft_len);
                    assert(log_fft_len <= MAX_LOG_LEN);
                    const Float factor = Float(1) / (size_t(1) << (log_fft_len - log_max_iter));
                    for (int i = 0; i < MAX_LOG_LEN; i++)
                    {
                        units[i] = getOmega(size_t(1) << (i + 1), 1, factor);
                    }
                    auto fp = reinterpret_cast<Float *>(table);
                    fp[0] = 1, fp[BLOCK] = 0;
                    for (int i = 1; i < BLOCK; i++)
                    {
                        C1 omega = getOmega(BLOCK, bitrev(i, LOG_BLOCK), factor);
                        fp[i] = omega.real(), fp[i + BLOCK] = omega.imag();
                    }
                }

                // Only for power of 2
                void reset(size_t i = 0)
                {
                    if (i == 0)
                    {
                        pop = 0, index = i;
                        return;
                    }
                    assert((i & (i - 1)) == 0);
                    assert(i % BLOCK == 0);
                    pop = 1, index = i / BLOCK;
                    int zero = hint_ctz(index);
                    auto fp = reinterpret_cast<Float *>(&units[zero + 1]);
                    table[1].real.set1(fp[0]);
                    table[1].imag.set1(fp[1]);
                    table[1] = table[1].mul(table[0]);
                }
                C2 iterate()
                {
                    C2 res = table[pop], unitx;
                    index++;
                    int zero = hint_ctz(index);
                    auto fp = reinterpret_cast<Float *>(&units[zero + 1]);
                    unitx.real.set1(fp[0]);
                    unitx.imag.set1(fp[1]);
                    pop -= zero;
                    table[pop + 1] = table[pop].mul(unitx);
                    pop++;
                    return res;
                }

            private:
                C1 units[MAX_LOG_LEN]{};
                C2 table[MAX_LOG_LEN]{};
                size_t index;
                int pop;
                int log_max_iter, log_fft_len;
            };

            template <size_t RI_DIFF = 1, typename Float>
            inline void dot_rfft(Float *inout0, Float *inout1, const Float *in0, const Float *in1,
                                 const std::complex<Float> &omega0, const Float factor = 1)
            {
                using Complex = std::complex<Float>;
                auto mul1 = [](Complex c0, Complex c1)
                {
                    return Complex(c0.imag() * c1.real() + c0.real() * c1.imag(),
                                   c0.imag() * c1.imag() - c0.real() * c1.real());
                };
                auto mul2 = [](Complex c0, Complex c1)
                {
                    return Complex(c0.real() * c1.imag() - c0.imag() * c1.real(),
                                   c0.real() * c1.real() + c0.imag() * c1.imag());
                };
                auto compute2 = [&omega0](Complex in0, Complex in1, Complex &out0, Complex &out1, auto Func)
                {
                    in1 = std::conj(in1);
                    transform2(in0, in1);
                    in1 = Func(in1, omega0);
                    out0 = in0 + in1;
                    out1 = std::conj(in0 - in1);
                };
                Complex c0, c1;
                {
                    Complex x0, x1, x2, x3;
                    c0.real(inout0[0]), c0.imag(inout0[RI_DIFF]), c1.real(inout1[0]), c1.imag(inout1[RI_DIFF]);
                    compute2(c0, c1, x0, x1, mul1);
                    c0.real(in0[0]), c0.imag(in0[RI_DIFF]), c1.real(in1[0]), c1.imag(in1[RI_DIFF]);
                    compute2(c0, c1, x2, x3, mul1);
                    x0 *= x2 * factor;
                    x1 *= x3 * factor;
                    compute2(x0, x1, c0, c1, mul2);
                }
                inout0[0] = c0.real(), inout0[RI_DIFF] = c0.imag();
                inout1[0] = c1.real(), inout1[RI_DIFF] = c1.imag();
            }
            template <typename Float>
            inline void dot_rfftX2(Float *inout0, Float *inout1, const Float *in0, const Float *in1, const Complex2<Float> &omega0, const Float2<Float> &inv)
            {
                using C2 = Complex2<Float>;
                auto mul1 = [](C2 c0, C2 c1)
                {
                    return C2(c0.imag * c1.real + c0.real * c1.imag,
                              c0.imag * c1.imag - c0.real * c1.real);
                };
                auto mul2 = [](C2 c0, C2 c1)
                {
                    return C2(c0.real * c1.imag - c0.imag * c1.real,
                              c0.real * c1.real + c0.imag * c1.imag);
                };
                auto compute2 = [&omega0](C2 c0, C2 c1, C2 &out0, C2 &out1, auto Func)
                {
                    C2 t0(c0.real + c1.real, c0.imag - c1.imag), t1(c0.real - c1.real, c0.imag + c1.imag);
                    t1 = Func(t1, omega0);
                    out0 = t0 + t1;
                    out1.real = t0.real - t1.real;
                    out1.imag = t1.imag - t0.imag;
                };
                C2 c0, c1;
                {
                    C2 x0, x1, x2, x3;
                    c0.load(inout0), c1.load(inout1);
                    compute2(c0, c1.reverse(), x0, x1, mul1);

                    c0.load(in0), c1.load(in1);
                    compute2(c0, c1.reverse(), x2, x3, mul1);
                    c0 = x0.mul(x2) * inv;
                    c1 = x1.mul(x3) * inv;
                    compute2(c0, c1, c0, c1, mul2);
                }
                c0.store(inout0), c1.reverse().store(inout1);
            }

            // inv = 1 / float_len in AVX function
            template <size_t RI_DIFF = 1, typename Float>
            inline void real_dot_binrev(Float in_out[], const Float in[], size_t float_len, Float inv = -1)
            {
                constexpr size_t MAX_LEN = 32;
                constexpr int LOG_LEN = hint_log2(MAX_LEN);
                static_assert(is_2pow(RI_DIFF));
                static_assert(RI_DIFF <= 8);
                assert(is_2pow(float_len));
                assert(float_len <= MAX_LEN);
                if (float_len < 2)
                {
                    return;
                }
                assert(float_len >= RI_DIFF * 2);
                auto idx_trans = [](size_t idx)
                {
                    return (idx / RI_DIFF) * RI_DIFF * 2 + idx % RI_DIFF;
                };
                auto get_omega = [](size_t idx, size_t rank)
                {
                    return std::polar<Float>(1, -HINT_PI * Float(idx) / rank);
                };
                using Complex = std::complex<Float>;
                static const Complex table[]{
                    get_omega(bitrev(4, LOG_LEN), MAX_LEN),
                    get_omega(bitrev(5, LOG_LEN), MAX_LEN),
                    get_omega(bitrev(8, LOG_LEN), MAX_LEN),
                    get_omega(bitrev(9, LOG_LEN), MAX_LEN),
                    get_omega(bitrev(10, LOG_LEN), MAX_LEN),
                    get_omega(bitrev(11, LOG_LEN), MAX_LEN),
                };
                inv = inv < 0 ? Float(2) / float_len : inv * Float(2);
                auto r0 = in_out[0], i0 = in_out[RI_DIFF], r1 = in[0], i1 = in[RI_DIFF];
                transform2(r0, i0);
                transform2(r1, i1);
                r0 *= r1, i0 *= i1;
                transform2(r0, i0);
                in_out[0] = r0 * 0.5 * inv, in_out[RI_DIFF] = i0 * 0.5 * inv;
                if (float_len >= 4)
                {
                    Complex temp(in_out[idx_trans(1)], in_out[idx_trans(1) + RI_DIFF]);
                    temp *= Complex(in[idx_trans(1)], in[idx_trans(1) + RI_DIFF]) * inv;
                    in_out[idx_trans(1)] = temp.real(), in_out[idx_trans(1) + RI_DIFF] = temp.imag();
                }
                if (float_len >= 8)
                {
                    inv *= Float(0.125);
                    dot_rfft<RI_DIFF>(&in_out[idx_trans(2)], &in_out[idx_trans(3)],
                                      &in[idx_trans(2)], &in[idx_trans(3)], Complex(COS_PI_8, -COS_PI_8), inv);
                }

                if (float_len >= 16)
                {
                    dot_rfft<RI_DIFF>(&in_out[idx_trans(4)], &in_out[idx_trans(7)],
                                      &in[idx_trans(4)], &in[idx_trans(7)], table[0], inv);
                    dot_rfft<RI_DIFF>(&in_out[idx_trans(5)], &in_out[idx_trans(6)],
                                      &in[idx_trans(5)], &in[idx_trans(6)], table[1], inv);
                }
                if (float_len >= 32)
                {
                    dot_rfft<RI_DIFF>(&in_out[idx_trans(8)], &in_out[idx_trans(15)],
                                      &in[idx_trans(8)], &in[idx_trans(15)], table[2], inv);
                    dot_rfft<RI_DIFF>(&in_out[idx_trans(9)], &in_out[idx_trans(14)],
                                      &in[idx_trans(9)], &in[idx_trans(14)], table[3], inv);
                    dot_rfft<RI_DIFF>(&in_out[idx_trans(10)], &in_out[idx_trans(13)],
                                      &in[idx_trans(10)], &in[idx_trans(13)], table[4], inv);
                    dot_rfft<RI_DIFF>(&in_out[idx_trans(11)], &in_out[idx_trans(12)],
                                      &in[idx_trans(11)], &in[idx_trans(12)], table[5], inv);
                }
            }

            template <typename Float>
            inline void real_dot_binrev2(Float in_out[], const Float in[], size_t float_len)
            {
                using Complex = std::complex<Float>;
                using F2 = Float2<Float>;
                Float inv = 1.0 / float_len;
                real_dot_binrev<2>(in_out, in, 16, inv);
                inv = 0.25 / float_len;
                const F2 invx = F2::from1(inv);
                BinRevTableC2HP<Float> table(31, 32);
                for (size_t begin = 16; begin < float_len; begin *= 2)
                {
                    table.reset(begin / 2);
                    auto it0 = in_out + begin, it1 = it0 + begin - 4;
                    auto it2 = in + begin, it3 = it2 + begin - 4;
                    for (; it0 < it1; it0 += 4, it1 -= 4, it2 += 4, it3 -= 4)
                    {
                        dot_rfftX2(it0, it1, it2, it3, table.iterate(), invx);
                    }
                }
            }

            template <typename Float>
            inline void real_conv(Float *in_out1, Float *in2, size_t float_len)
            {
                assert(is_2pow(float_len));
                assert(float_len <= FFT_MAX_LEN * 2);
                static FFT<Float> fft;
                fft.expand(float_len);
                fft.template dif<true>(in_out1, float_len);
                if (in_out1 != in2)
                {
                    fft.template dif<true>(in2, float_len);
                }
                real_dot_binrev2(in_out1, in2, float_len);
                fft.template idit<true>(in_out1, float_len);
            }
            template <typename Float>
            inline void real_dot_binrev2_truncate(Float in_out[], const Float in[], size_t float_len, size_t conv_len)
            {
                using F2 = Float2<Float>;
                assert(is_2pow(float_len) && float_len >= 16);
                assert(conv_len <= float_len && conv_len > float_len / 2 && conv_len % 4 == 0);
                conv_len = std::min(conv_len, float_len / 4 * 3);
                Float inv = Float(1) / float_len;
                real_dot_binrev<2>(in_out, in, 16, inv);
                inv = Float(0.25) / float_len;
                const F2 invx = F2::from1(inv);
                BinRevTableC2HP<Float> table(31, 32);
                for (size_t begin = 16; begin < float_len; begin *= 2)
                {
                    table.reset(begin / 2);
                    auto it0 = in_out + begin, it1 = it0 + begin - 4;
                    auto it2 = in + begin, it3 = it2 + begin - 4;
                    auto end = std::min(in_out + conv_len, it0 + begin / 2);
                    for (; it0 < end; it0 += 4, it1 -= 4, it2 += 4, it3 -= 4)
                    {
                        dot_rfftX2(it0, it1, it2, it3, table.iterate(), invx);
                    }
                }
            }

            template <typename Float>
            inline void real_conv_truncate(Float *in_out1, Float *in2, size_t float_len, size_t conv_len)
            {
                assert(is_2pow(float_len) && float_len >= 16);
                assert(float_len <= FFT_MAX_LEN * 2);
                assert(conv_len > 0 && conv_len <= float_len);
                size_t valid_len = conv_len;
                if (conv_len <= float_len / 2)
                {
                    float_len = std::max<size_t>(16, int_ceil2(conv_len));
                }
                if (conv_len == float_len)
                {
                    real_conv(in_out1, in2, float_len);
                    return;
                }
                const size_t block = std::max<size_t>(4, float_len / 4); // 冗余
                conv_len = std::min(((conv_len + block - 1) / block) * block, float_len);
                fill_zero(in_out1 + valid_len, in_out1 + conv_len);
                if (in_out1 != in2)
                {
                    fill_zero(in2 + valid_len, in2 + conv_len);
                }
                static FFT<Float> fft;
                fft.expand(float_len);
                fft.template difTruncateRealTop<true>(in_out1, float_len, conv_len);
                if (in_out1 != in2)
                {
                    fft.template difTruncateRealTop<true>(in2, float_len, conv_len);
                }
                real_dot_binrev2_truncate(in_out1, in2, float_len, conv_len);
                fft.template iditTruncateTop<true>(in_out1, float_len, conv_len);
            }
        }
    }
}

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tft_test
{
    using hint::Complex2;
    using hint::fill_zero;
    using hint::int_ceil2;
    using hint::transform::fft::FFT;

    struct CaseFailure
    {
        size_t float_len;
        size_t valid_len;
        double rel_err;
    };

    inline std::vector<double> make_random_vec(size_t len, std::mt19937_64 &rng)
    {
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        std::vector<double> v(len);
        for (size_t i = 0; i < len; ++i)
        {
            v[i] = dist(rng);
        }
        return v;
    }

    inline double calc_rel_err(const double *test, const double *ref, size_t len, double scale = 1.0)
    {
        double max_diff = 0.0;
        double max_ref = 0.0;
        for (size_t i = 0; i < len; ++i)
        {
            if (std::isnan(test[i]) || std::isnan(ref[i]))
            {
                return std::numeric_limits<double>::quiet_NaN();
            }
            const double val = test[i] * scale;
            max_diff = std::max(max_diff, std::abs(val - ref[i]));
            max_ref = std::max(max_ref, std::abs(ref[i]));
        }
        return (max_ref > 0.0) ? (max_diff / max_ref) : max_diff;
    }

    inline bool is_err_bad(double err, double tol)
    {
        return std::isnan(err) || err > tol;
    }

    inline void update_worst(double &worst, double err)
    {
        if (std::isnan(err))
        {
            worst = err;
        }
        else if (!std::isnan(worst))
        {
            worst = std::max(worst, err);
        }
    }

    inline void print_summary(const char *name, size_t total_cases, double worst_err,
                              const std::vector<CaseFailure> &failures)
    {
        std::cout << std::left << std::setw(30) << name
                  << " | cases: " << std::setw(5) << total_cases
                  << " | pass: " << std::setw(5) << (total_cases - failures.size())
                  << " | fail: " << std::setw(4) << failures.size()
                  << " | worst_rel_err: " << std::scientific << std::setprecision(2) << worst_err << "\n";
        const size_t show = std::min<size_t>(failures.size(), 8);
        for (size_t i = 0; i < show; ++i)
        {
            std::cout << "    [FAIL] float_len=" << failures[i].float_len
                      << ", valid_len=" << failures[i].valid_len
                      << ", rel_err=" << failures[i].rel_err << "\n";
        }
        if (failures.size() > show)
        {
            std::cout << "    ... (" << (failures.size() - show) << " more failed cases)\n";
        }
    }

    // 1. 测试 difTruncate (前缀截断)
    bool test_difTruncate(FFT<double> &fft, std::mt19937_64 &rng, double tol = 1e-11)
    {
        size_t total = 0;
        double worst_err = 0.0;
        std::vector<CaseFailure> failures;

        for (size_t float_len : {size_t(4), size_t(8), size_t(16), size_t(32), size_t(64),
                                 size_t(128), size_t(256), size_t(512), size_t(1024), size_t(4096)})
        {
            for (size_t valid_len = 4; valid_len <= float_len; valid_len += 4)
            {
                auto src = make_random_vec(float_len, rng);
                auto ref = src, out = src;
                fft.template dif<false>(ref.data(), float_len);
                fft.difTruncate(out.data(), float_len, valid_len);

                const double err = calc_rel_err(out.data(), ref.data(), valid_len);
                update_worst(worst_err, err);
                if (is_err_bad(err, tol))
                {
                    failures.push_back({float_len, valid_len, err});
                }
                ++total;
            }
        }
        print_summary("difTruncate", total, worst_err, failures);
        return failures.empty();
    }

    // 2. 测试 difTruncateTail (后缀截断 [float_len - valid_len, float_len))
    bool test_difTruncateTail(FFT<double> &fft, std::mt19937_64 &rng, double tol = 1e-11)
    {
        size_t total = 0;
        double worst_err = 0.0;
        std::vector<CaseFailure> failures;

        for (size_t float_len : {size_t(4), size_t(8), size_t(16), size_t(32), size_t(64),
                                 size_t(128), size_t(256), size_t(512), size_t(1024), size_t(4096)})
        {
            for (size_t valid_len = 4; valid_len <= float_len; valid_len += 4)
            {
                auto src = make_random_vec(float_len, rng);
                auto ref = src, out = src;
                fft.template dif<false>(ref.data(), float_len);
                fft.difTruncateTail(out.data(), float_len, valid_len);

                const size_t tail_pos = float_len - valid_len;
                const double err = calc_rel_err(out.data() + tail_pos, ref.data() + tail_pos, valid_len);
                update_worst(worst_err, err);
                if (is_err_bad(err, tol))
                {
                    failures.push_back({float_len, valid_len, err});
                }
                ++total;
            }
        }
        print_summary("difTruncateTail", total, worst_err, failures);
        return failures.empty();
    }

    // 3. 测试 difTruncateTop<RIRI_IN> (NaN 毒丸验证不读零尾部)
    template <bool RIRI_IN>
    bool test_difTruncateTop(FFT<double> &fft, std::mt19937_64 &rng, double tol = 1e-11)
    {
        size_t total = 0;
        double worst_err = 0.0;
        std::vector<CaseFailure> failures;
        const double nan_val = std::numeric_limits<double>::quiet_NaN();

        for (size_t float_len : {size_t(4), size_t(8), size_t(16), size_t(32), size_t(64),
                                 size_t(128), size_t(256), size_t(512), size_t(1024), size_t(4096)})
        {
            for (size_t valid_len = float_len / 2 + 4; valid_len <= float_len; valid_len += 4)
            {
                auto src = make_random_vec(valid_len, rng);
                std::vector<double> ref(float_len, 0.0);
                std::copy(src.begin(), src.end(), ref.begin());
                fft.template dif<RIRI_IN>(ref.data(), float_len);

                std::vector<double> out(float_len, nan_val);
                std::copy(src.begin(), src.end(), out.begin());
                fft.template difTruncateTop<RIRI_IN>(out.data(), float_len, valid_len);

                const double err = calc_rel_err(out.data(), ref.data(), valid_len);
                update_worst(worst_err, err);
                if (is_err_bad(err, tol))
                {
                    failures.push_back({float_len, valid_len, err});
                }
                ++total;
            }
        }
        print_summary(RIRI_IN ? "difTruncateTop<true>" : "difTruncateTop<false>",
                      total, worst_err, failures);
        return failures.empty();
    }

    // 4. 测试 difTruncateRealTop<RIRI_IN> (NaN 毒丸 + 对称双区间校验)
    template <bool RIRI_IN>
    bool test_difTruncateRealTop(FFT<double> &fft, std::mt19937_64 &rng, double tol = 1e-11)
    {
        size_t total = 0;
        double worst_err = 0.0;
        std::vector<CaseFailure> failures;
        const double nan_val = std::numeric_limits<double>::quiet_NaN();

        for (size_t float_len : {size_t(16), size_t(32), size_t(64), size_t(128),
                                 size_t(256), size_t(512), size_t(1024), size_t(4096)})
        {
            for (size_t valid_len = float_len / 2 + 4; valid_len <= float_len; valid_len += 4)
            {
                auto src = make_random_vec(valid_len, rng);
                std::vector<double> ref(float_len, 0.0);
                std::copy(src.begin(), src.end(), ref.begin());
                fft.template dif<RIRI_IN>(ref.data(), float_len);

                std::vector<double> out(float_len, nan_val);
                std::copy(src.begin(), src.end(), out.begin());
                fft.template difTruncateRealTop<RIRI_IN>(out.data(), float_len, valid_len);

                double err = 0.0;
                if (valid_len <= float_len * 3 / 4)
                {
                    const size_t shift = valid_len - float_len / 2;
                    const size_t tail_pos = float_len - shift;
                    const double err_head = calc_rel_err(out.data(), ref.data(), valid_len);
                    const double err_tail = calc_rel_err(out.data() + tail_pos, ref.data() + tail_pos, shift);
                    err = (std::isnan(err_head) || std::isnan(err_tail))
                              ? std::numeric_limits<double>::quiet_NaN()
                              : std::max(err_head, err_tail);
                }
                else
                {
                    err = calc_rel_err(out.data(), ref.data(), float_len);
                }
                update_worst(worst_err, err);
                if (is_err_bad(err, tol))
                {
                    failures.push_back({float_len, valid_len, err});
                }
                ++total;
            }
        }
        print_summary(RIRI_IN ? "difTruncateRealTop<true>" : "difTruncateRealTop<false>",
                      total, worst_err, failures);
        return failures.empty();
    }

    // 5. 测试 iditTruncate (混合域逆变换)
    bool test_iditTruncate(FFT<double> &fft, std::mt19937_64 &rng, double tol = 1e-10)
    {
        size_t total = 0;
        double worst_err = 0.0;
        std::vector<CaseFailure> failures;

        for (size_t float_len : {size_t(4), size_t(8), size_t(16), size_t(32), size_t(64),
                                 size_t(128), size_t(256), size_t(512), size_t(1024)})
        {
            const double scale = static_cast<double>(float_len / 2);
            const double inv_scale = 1.0 / scale;

            for (size_t valid_len = 4; valid_len <= float_len; valid_len += 4)
            {
                auto orig_time = make_random_vec(float_len, rng);
                auto freq = orig_time;
                fft.template dif<false>(freq.data(), float_len);

                std::vector<double> work(float_len);
                std::copy(freq.begin(), freq.begin() + valid_len, work.begin());
                for (size_t i = valid_len; i < float_len; ++i)
                {
                    work[i] = orig_time[i] * scale;
                }

                fft.iditTruncate(work.data(), float_len, valid_len);

                const double err = calc_rel_err(work.data(), orig_time.data(), valid_len, inv_scale);
                update_worst(worst_err, err);
                if (is_err_bad(err, tol))
                {
                    failures.push_back({float_len, valid_len, err});
                }
                ++total;
            }
        }
        print_summary("iditTruncate (mixed)", total, worst_err, failures);
        return failures.empty();
    }

    // 6. 测试 iditTruncateTop<RIRI_OUT> (NaN 毒丸验证不读零尾部)
    template <bool RIRI_OUT>
    bool test_iditTruncateTop(FFT<double> &fft, std::mt19937_64 &rng, double tol = 1e-10)
    {
        size_t total = 0;
        double worst_err = 0.0;
        std::vector<CaseFailure> failures;
        const double nan_val = std::numeric_limits<double>::quiet_NaN();

        for (size_t float_len : {size_t(4), size_t(8), size_t(16), size_t(32), size_t(64),
                                 size_t(128), size_t(256), size_t(512), size_t(1024), size_t(4096)})
        {
            const double inv_scale = 1.0 / static_cast<double>(float_len / 2);

            for (size_t valid_len = float_len / 2 + 4; valid_len <= float_len; valid_len += 4)
            {
                auto orig_time = make_random_vec(valid_len, rng);
                orig_time.resize(float_len, 0.0);

                auto freq = orig_time;
                fft.template dif<RIRI_OUT>(freq.data(), float_len);

                std::vector<double> work(float_len, nan_val);
                std::copy(freq.begin(), freq.begin() + valid_len, work.begin());

                fft.template iditTruncateTop<RIRI_OUT>(work.data(), float_len, valid_len);

                const double err = calc_rel_err(work.data(), orig_time.data(), valid_len, inv_scale);
                update_worst(worst_err, err);
                if (is_err_bad(err, tol))
                {
                    failures.push_back({float_len, valid_len, err});
                }
                ++total;
            }
        }
        print_summary(RIRI_OUT ? "iditTruncateTop<true>" : "iditTruncateTop<false>",
                      total, worst_err, failures);
        return failures.empty();
    }

    // 7. 测试 real_dot_binrev2_truncate (中间未计算区填 NaN 验证绝不误读)
    bool test_real_dot_binrev2_truncate(FFT<double> &fft, std::mt19937_64 &rng, double tol = 1e-11)
    {
        size_t total = 0;
        double worst_err = 0.0;
        std::vector<CaseFailure> failures;
        const double nan_val = std::numeric_limits<double>::quiet_NaN();

        for (size_t float_len : {size_t(16), size_t(32), size_t(64), size_t(128), size_t(256), size_t(1024)})
        {
            for (size_t valid_len = float_len / 2 + 4; valid_len <= float_len; valid_len += 4)
            {
                auto a = make_random_vec(float_len, rng);
                auto b = make_random_vec(float_len, rng);
                fft.template dif<true>(a.data(), float_len);
                fft.template dif<true>(b.data(), float_len);

                auto ref_a = a;
                hint::transform::fft::real_dot_binrev2(ref_a.data(), b.data(), float_len);

                auto test_a = a, test_b = b;
                if (valid_len < float_len * 3 / 4)
                {
                    const size_t gap_end = float_len - (valid_len - float_len / 2);
                    std::fill(test_a.begin() + valid_len, test_a.begin() + gap_end, nan_val);
                    std::fill(test_b.begin() + valid_len, test_b.begin() + gap_end, nan_val);
                }
                hint::transform::fft::real_dot_binrev2_truncate(test_a.data(), test_b.data(), float_len, valid_len);

                const double err = calc_rel_err(test_a.data(), ref_a.data(), valid_len);
                update_worst(worst_err, err);
                if (is_err_bad(err, tol))
                {
                    failures.push_back({float_len, valid_len, err});
                }
                ++total;
            }
        }
        print_summary("real_dot_binrev2_truncate", total, worst_err, failures);
        return failures.empty();
    }

    // 8. 端到端复数线性卷积校验 (对拍朴素 O(n^2))
    bool test_tft_complex_conv(FFT<double> &fft, std::mt19937_64 &rng, double tol = 1e-10)
    {
        size_t total = 0;
        double worst_err = 0.0;
        std::vector<CaseFailure> failures;
        const double nan_val = std::numeric_limits<double>::quiet_NaN();

        const std::vector<std::pair<size_t, size_t>> lens = {
            {3, 3}, {4, 4}, {5, 4}, {7, 7}, {9, 8}, {14, 14}, {17, 16}, {25, 25}, {33, 32}, {65, 64}, {129, 128}, {150, 140}, {200, 190}, {257, 256}, {380, 350}, {512, 513}, {1, 200}, {200, 1}};

        for (auto [nA, nB] : lens)
        {
            const size_t n_out = nA + nB - 1;
            const size_t valid_len = ((n_out + 1) & ~size_t(1)) * 2;
            const size_t float_len = int_ceil2(valid_len);

            auto a_riri = make_random_vec(nA * 2, rng);
            auto b_riri = make_random_vec(nB * 2, rng);
            std::vector<double> ref(n_out * 2, 0.0);
            for (size_t i = 0; i < nA; ++i)
            {
                const double ar = a_riri[2 * i], ai = a_riri[2 * i + 1];
                for (size_t j = 0; j < nB; ++j)
                {
                    const double br = b_riri[2 * j], bi = b_riri[2 * j + 1];
                    ref[2 * (i + j)] += ar * br - ai * bi;
                    ref[2 * (i + j) + 1] += ar * bi + ai * br;
                }
            }

            std::vector<double> bufA(float_len, nan_val), bufB(float_len, nan_val);
            std::copy(a_riri.begin(), a_riri.end(), bufA.begin());
            std::fill(bufA.begin() + nA * 2, bufA.begin() + valid_len, 0.0);
            std::copy(b_riri.begin(), b_riri.end(), bufB.begin());
            std::fill(bufB.begin() + nB * 2, bufB.begin() + valid_len, 0.0);

            fft.template difTruncateTop<true>(bufA.data(), float_len, valid_len);
            fft.template difTruncateTop<true>(bufB.data(), float_len, valid_len);

            const double inv_scale = 1.0 / static_cast<double>(float_len / 2);
            auto *ca = reinterpret_cast<Complex2<double> *>(bufA.data());
            const auto *cb = reinterpret_cast<const Complex2<double> *>(bufB.data());
            for (size_t i = 0; i < valid_len / 4; ++i)
            {
                ca[i] = ca[i].mul(cb[i]) * inv_scale;
            }
            fft.template iditTruncateTop<true>(bufA.data(), float_len, valid_len);

            const double err = calc_rel_err(bufA.data(), ref.data(), n_out * 2);
            update_worst(worst_err, err);
            if (is_err_bad(err, tol))
            {
                failures.push_back({float_len, valid_len, err});
            }
            ++total;
        }
        print_summary("tft_complex_conv (e2e)", total, worst_err, failures);
        return failures.empty();
    }

    // 9. 端到端实数截断卷积校验 (含 A*B 及自卷积 A*A，尾部填 NaN，对拍朴素 O(n^2))
    bool test_real_conv_truncate(std::mt19937_64 &rng, double tol = 1e-10)
    {
        size_t total = 0;
        double worst_err = 0.0;
        std::vector<CaseFailure> failures;
        const double nan_val = std::numeric_limits<double>::quiet_NaN();

        const std::vector<std::pair<size_t, size_t>> lens = {
            {6, 6}, {7, 6}, {8, 8}, {9, 9}, {10, 10}, {13, 12}, {17, 17}, {25, 24}, {33, 33}, {48, 48}, {65, 64}, {96, 97}, {129, 128}, {190, 180}, {257, 256}, {380, 350}, {513, 512}, {1, 300}, {300, 1}};

        for (auto [nA, nB] : lens)
        {
            const size_t n_out = nA + nB - 1;
            const size_t valid_len = (n_out + 3) & ~size_t(3);
            const size_t float_len = std::max<size_t>(16, int_ceil2(valid_len));

            auto a = make_random_vec(nA, rng);
            auto b = make_random_vec(nB, rng);
            std::vector<double> ref(n_out, 0.0);
            for (size_t i = 0; i < nA; ++i)
            {
                for (size_t j = 0; j < nB; ++j)
                {
                    ref[i + j] += a[i] * b[j];
                }
            }

            std::vector<double> bufA(float_len, nan_val), bufB(float_len, nan_val);
            std::copy(a.begin(), a.end(), bufA.begin());
            std::fill(bufA.begin() + nA, bufA.begin() + valid_len, 0.0);
            std::copy(b.begin(), b.end(), bufB.begin());
            std::fill(bufB.begin() + nB, bufB.begin() + valid_len, 0.0);

            hint::transform::fft::real_conv_truncate(bufA.data(), bufB.data(), float_len, n_out);

            const double err = calc_rel_err(bufA.data(), ref.data(), n_out);
            update_worst(worst_err, err);
            if (is_err_bad(err, tol))
            {
                failures.push_back({float_len, valid_len, err});
            }
            ++total;

            // 自卷积测试 (in_out1 == in2)
            if (nA == nB)
            {
                std::vector<double> ref_sq(n_out, 0.0);
                for (size_t i = 0; i < nA; ++i)
                {
                    for (size_t j = 0; j < nA; ++j)
                    {
                        ref_sq[i + j] += a[i] * a[j];
                    }
                }
                std::vector<double> bufSq(float_len, nan_val);
                std::copy(a.begin(), a.end(), bufSq.begin());
                std::fill(bufSq.begin() + nA, bufSq.begin() + valid_len, 0.0);

                hint::transform::fft::real_conv_truncate(bufSq.data(), bufSq.data(), float_len, n_out);

                const double err_sq = calc_rel_err(bufSq.data(), ref_sq.data(), n_out);
                update_worst(worst_err, err_sq);
                if (is_err_bad(err_sq, tol))
                {
                    failures.push_back({float_len, valid_len, err_sq});
                }
                ++total;
            }
        }
        print_summary("real_conv_truncate (e2e+sq)", total, worst_err, failures);
        return failures.empty();
    }

    bool run_correctness_suite()
    {
        FFT<double> fft;
        fft.expand(size_t(1) << 16);
        std::mt19937_64 rng(20261215ULL);

        std::cout << "=== [1/3] Running Full Truncated FFT Correctness Suite ===\n";
        bool ok = true;
        ok &= test_difTruncate(fft, rng);
        ok &= test_difTruncateTail(fft, rng);
        ok &= test_difTruncateTop<false>(fft, rng);
        ok &= test_difTruncateTop<true>(fft, rng);
        ok &= test_difTruncateRealTop<false>(fft, rng);
        ok &= test_difTruncateRealTop<true>(fft, rng);
        ok &= test_iditTruncate(fft, rng);
        ok &= test_iditTruncateTop<false>(fft, rng);
        ok &= test_iditTruncateTop<true>(fft, rng);
        ok &= test_real_dot_binrev2_truncate(fft, rng);
        ok &= test_tft_complex_conv(fft, rng);
        ok &= test_real_conv_truncate(rng);
        std::cout << "=== Correctness Result: " << (ok ? "ALL PASSED" : "FAILED") << " ===\n\n";
        return ok;
    }

    struct BenchPoint
    {
        size_t seg, n_out;
        double ratio, full_med, full_min, tft_med, tft_min;
        double speedup, saved_pct, rel_err;
    };

    inline void print_bench_table(const std::string &title, const char *full_col, const char *tft_col,
                                  const std::vector<BenchPoint> &results)
    {
        auto fmt = [](double val, int prec, const char *suffix)
        {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(prec) << val << suffix;
            return oss.str();
        };

        std::cout << title << "\n";
        std::cout << std::left
                  << std::setw(5) << "Pt" << std::setw(10) << "n_out" << std::setw(8) << "t/L"
                  << std::setw(13) << full_col << std::setw(13) << "Full_min"
                  << std::setw(13) << tft_col << std::setw(13) << "TFT_min"
                  << std::setw(9) << "Speedup" << std::setw(9) << "Saved" << std::setw(10) << "RelErr" << "\n"
                  << std::string(103, '-') << "\n";

        for (const auto &r : results)
        {
            std::cout << std::left
                      << std::setw(5) << r.seg << std::setw(10) << r.n_out
                      << std::fixed << std::setprecision(4) << std::setw(8) << r.ratio
                      << std::setw(13) << fmt(r.full_med, 3, " ms")
                      << std::setw(13) << fmt(r.full_min, 3, " ms")
                      << std::setw(13) << fmt(r.tft_med, 3, " ms")
                      << std::setw(13) << fmt(r.tft_min, 3, " ms")
                      << std::setw(9) << fmt(r.speedup, 2, "x")
                      << std::setw(9) << fmt(r.saved_pct, 1, "%")
                      << std::scientific << std::setprecision(2) << std::setw(10) << r.rel_err << "\n";
        }

        std::cout << "\n[8 Segments Progression (TFT median)]\n"
                  << std::left << std::setw(8) << "Seg" << std::setw(24) << "Range (n_out)"
                  << std::setw(14) << "Start (ms)" << std::setw(14) << "End (ms)"
                  << std::setw(14) << "Delta (ms)" << "\n"
                  << std::string(74, '-') << "\n";

        for (size_t i = 0; i + 1 < results.size(); ++i)
        {
            const auto &a = results[i];
            const auto &b = results[i + 1];
            std::string range = std::to_string(a.n_out) + " -> " + std::to_string(b.n_out);
            std::cout << std::left << std::setw(8) << (i + 1) << std::setw(24) << range
                      << std::fixed << std::setprecision(3)
                      << std::setw(14) << a.tft_med << std::setw(14) << b.tft_med
                      << std::showpos << std::setw(14) << (b.tft_med - a.tft_med)
                      << std::noshowpos << "\n";
        }
        std::cout << "\n";
    }

    // 复数卷积基准引擎
    class ComplexConvBenchEngine
    {
    public:
        explicit ComplexConvBenchEngine(size_t max_complex_len)
        {
            const size_t float_len = int_ceil2(max_complex_len) * 2;
            fft_.expand(float_len);
            buf_a_.resize(float_len, 0.0);
            buf_b_.resize(float_len, 0.0);
        }

        void convolve_full(const double *f, size_t nf, const double *g, size_t ng, double *out)
        {
            const size_t n_out = nf + ng - 1;
            const size_t L = int_ceil2(n_out);
            const size_t float_len = L * 2;

            double *a = buf_a_.data(), *b = buf_b_.data();
            std::memcpy(a, f, nf * 2 * sizeof(double));
            fill_zero(a + nf * 2, a + float_len);
            std::memcpy(b, g, ng * 2 * sizeof(double));
            fill_zero(b + ng * 2, b + float_len);

            fft_.template dif<true>(a, float_len);
            fft_.template dif<true>(b, float_len);

            const double inv_L = 1.0 / static_cast<double>(L);
            auto *ca = reinterpret_cast<Complex2<double> *>(a);
            const auto *cb = reinterpret_cast<const Complex2<double> *>(b);
            for (size_t i = 0; i < L / 2; ++i)
            {
                ca[i] = ca[i].mul(cb[i]) * inv_L;
            }
            fft_.template idit<true>(a, float_len);
            std::memcpy(out, a, n_out * 2 * sizeof(double));
        }

        void convolve_tft(const double *f, size_t nf, const double *g, size_t ng,
                          double *out, size_t align_complex = 2)
        {
            const size_t n_out = nf + ng - 1;
            const size_t L = int_ceil2(n_out);
            const size_t t_complex = std::min(L, ((n_out + align_complex - 1) / align_complex) * align_complex);
            const size_t float_len = L * 2, valid_len = t_complex * 2;

            double *a = buf_a_.data(), *b = buf_b_.data();
            std::memcpy(a, f, nf * 2 * sizeof(double));
            fill_zero(a + nf * 2, a + valid_len);
            std::memcpy(b, g, ng * 2 * sizeof(double));
            fill_zero(b + ng * 2, b + valid_len);

            fft_.template difTruncateTop<true>(a, float_len, valid_len);
            fft_.template difTruncateTop<true>(b, float_len, valid_len);

            const double inv_L = 1.0 / static_cast<double>(L);
            auto *ca = reinterpret_cast<Complex2<double> *>(a);
            const auto *cb = reinterpret_cast<const Complex2<double> *>(b);
            for (size_t i = 0; i < valid_len / 4; ++i)
            {
                ca[i] = ca[i].mul(cb[i]) * inv_L;
            }
            fft_.template iditTruncateTop<true>(a, float_len, valid_len);
            std::memcpy(out, a, n_out * 2 * sizeof(double));
        }

    private:
        FFT<double> fft_;
        std::vector<double> buf_a_, buf_b_;
    };

    // 复数卷积 L = 2^20 8 分段基准测试
    void run_bench_complex_L20_8seg(size_t align_complex = 2)
    {
        using Clock = std::chrono::steady_clock;
        constexpr size_t L = size_t(1) << 20;
        constexpr size_t HALF = L >> 1, STEP = HALF >> 3;
        constexpr int BATCHES = 9, REPS = 5;

        ComplexConvBenchEngine engine(L);
        {
            std::mt19937_64 warm_rng(999ULL);
            auto wf = make_random_vec((HALF / 2 + 1) * 2, warm_rng);
            auto wg = make_random_vec((HALF / 2 + 1) * 2, warm_rng);
            std::vector<double> wout((HALF + 1) * 2);
            for (int i = 0; i < 3; ++i)
            {
                engine.convolve_full(wf.data(), HALF / 2 + 1, wg.data(), HALF / 2 + 1, wout.data());
                engine.convolve_tft(wf.data(), HALF / 2 + 1, wg.data(), HALF / 2 + 1, wout.data(), align_complex);
            }
        }

        const std::vector<size_t> points = {
            HALF + 1, HALF + 1 * STEP, HALF + 2 * STEP, HALF + 3 * STEP,
            HALF + 4 * STEP, HALF + 5 * STEP, HALF + 6 * STEP, HALF + 7 * STEP, L};

        std::mt19937_64 rng(20261211ULL);
        volatile double sink = 0.0;
        std::vector<BenchPoint> results;
        results.reserve(points.size());

        for (size_t seg = 0; seg < points.size(); ++seg)
        {
            const size_t n_out = points[seg];
            const size_t nf = (n_out + 1) / 2, ng = n_out + 1 - nf;
            auto f = make_random_vec(nf * 2, rng);
            auto g = make_random_vec(ng * 2, rng);
            std::vector<double> out_full(n_out * 2), out_tft(n_out * 2);

            engine.convolve_full(f.data(), nf, g.data(), ng, out_full.data());
            engine.convolve_tft(f.data(), nf, g.data(), ng, out_tft.data(), align_complex);
            const double rel_err = calc_rel_err(out_tft.data(), out_full.data(), n_out * 2);
            if (is_err_bad(rel_err, 1e-9))
            {
                throw std::runtime_error("Complex bench accuracy check failed at n_out=" + std::to_string(n_out));
            }

            std::vector<double> s_full(BATCHES), s_tft(BATCHES);
            for (int b = 0; b < BATCHES; ++b)
            {
                auto t0 = Clock::now();
                for (int r = 0; r < REPS; ++r)
                {
                    engine.convolve_full(f.data(), nf, g.data(), ng, out_full.data());
                    sink = out_full[0];
                }
                auto t1 = Clock::now();
                s_full[b] = std::chrono::duration<double, std::milli>(t1 - t0).count() / REPS;

                auto t2 = Clock::now();
                for (int r = 0; r < REPS; ++r)
                {
                    engine.convolve_tft(f.data(), nf, g.data(), ng, out_tft.data(), align_complex);
                    sink = out_tft[0];
                }
                auto t3 = Clock::now();
                s_tft[b] = std::chrono::duration<double, std::milli>(t3 - t2).count() / REPS;
            }
            std::sort(s_full.begin(), s_full.end());
            std::sort(s_tft.begin(), s_tft.end());
            const double f_med = s_full[BATCHES / 2], t_med = s_tft[BATCHES / 2];

            results.push_back({seg, n_out, static_cast<double>(n_out) / L,
                               f_med, s_full.front(), t_med, s_tft.front(),
                               f_med / t_med, (1.0 - t_med / f_med) * 100.0, rel_err});
        }
        (void)sink;

        std::ostringstream title;
        title << "=== [2/3] Complex Conv Benchmark (L = 2^20, align_complex = " << align_complex
              << ", " << BATCHES << "x" << REPS << " interleaved) ===";
        print_bench_table(title.str(), "Full_med", "TFT_med", results);
    }

    // 实数卷积 N = 2^21 (2,097,152 reals) 8 分段基准测试：real_conv vs real_conv_truncate
    void run_bench_real_N21_8seg()
    {
        using Clock = std::chrono::steady_clock;
        constexpr size_t N = size_t(1) << 21;
        constexpr size_t HALF = N >> 1, STEP = HALF >> 3;
        constexpr int BATCHES = 9, REPS = 5;

        std::vector<double> buf_a(N, 0.0), buf_b(N, 0.0);

        auto run_real_full = [&](const std::vector<double> &f, const std::vector<double> &g, double *out, size_t n_out)
        {
            std::memcpy(buf_a.data(), f.data(), f.size() * sizeof(double));
            fill_zero(buf_a.data() + f.size(), buf_a.data() + N);
            std::memcpy(buf_b.data(), g.data(), g.size() * sizeof(double));
            fill_zero(buf_b.data() + g.size(), buf_b.data() + N);
            hint::transform::fft::real_conv(buf_a.data(), buf_b.data(), N);
            std::memcpy(out, buf_a.data(), n_out * sizeof(double));
        };

        auto run_real_trunc = [&](const std::vector<double> &f, const std::vector<double> &g, double *out, size_t n_out)
        {
            const size_t valid_len = (n_out + 3) & ~size_t(3);
            std::memcpy(buf_a.data(), f.data(), f.size() * sizeof(double));
            fill_zero(buf_a.data() + f.size(), buf_a.data() + valid_len);
            std::memcpy(buf_b.data(), g.data(), g.size() * sizeof(double));
            fill_zero(buf_b.data() + g.size(), buf_b.data() + valid_len);
            hint::transform::fft::real_conv_truncate(buf_a.data(), buf_b.data(), N, n_out);
            std::memcpy(out, buf_a.data(), n_out * sizeof(double));
        };

        // Warm up
        {
            std::mt19937_64 warm_rng(777ULL);
            auto wf = make_random_vec(HALF / 2 + 1, warm_rng);
            auto wg = make_random_vec(HALF / 2 + 1, warm_rng);
            std::vector<double> wout(HALF + 1);
            for (int i = 0; i < 3; ++i)
            {
                run_real_full(wf, wg, wout.data(), HALF + 1);
                run_real_trunc(wf, wg, wout.data(), HALF + 1);
            }
        }

        const std::vector<size_t> points = {
            HALF + 1, HALF + 1 * STEP, HALF + 2 * STEP, HALF + 3 * STEP,
            HALF + 4 * STEP, HALF + 5 * STEP, HALF + 6 * STEP, HALF + 7 * STEP, N};

        std::mt19937_64 rng(20261215ULL);
        volatile double sink = 0.0;
        std::vector<BenchPoint> results;
        results.reserve(points.size());

        for (size_t seg = 0; seg < points.size(); ++seg)
        {
            const size_t n_out = points[seg];
            const size_t nf = (n_out + 1) / 2, ng = n_out + 1 - nf;
            auto f = make_random_vec(nf, rng);
            auto g = make_random_vec(ng, rng);
            std::vector<double> out_full(n_out), out_tft(n_out);

            run_real_full(f, g, out_full.data(), n_out);
            run_real_trunc(f, g, out_tft.data(), n_out);
            const double rel_err = calc_rel_err(out_tft.data(), out_full.data(), n_out);
            if (is_err_bad(rel_err, 1e-9))
            {
                throw std::runtime_error("Real bench accuracy check failed at n_out=" + std::to_string(n_out));
            }

            std::vector<double> s_full(BATCHES), s_tft(BATCHES);
            for (int b = 0; b < BATCHES; ++b)
            {
                auto t0 = Clock::now();
                for (int r = 0; r < REPS; ++r)
                {
                    run_real_full(f, g, out_full.data(), n_out);
                    sink = out_full[0];
                }
                auto t1 = Clock::now();
                s_full[b] = std::chrono::duration<double, std::milli>(t1 - t0).count() / REPS;

                auto t2 = Clock::now();
                for (int r = 0; r < REPS; ++r)
                {
                    run_real_trunc(f, g, out_tft.data(), n_out);
                    sink = out_tft[0];
                }
                auto t3 = Clock::now();
                s_tft[b] = std::chrono::duration<double, std::milli>(t3 - t2).count() / REPS;
            }
            std::sort(s_full.begin(), s_full.end());
            std::sort(s_tft.begin(), s_tft.end());
            const double f_med = s_full[BATCHES / 2], t_med = s_tft[BATCHES / 2];

            results.push_back({seg, n_out, static_cast<double>(n_out) / N,
                               f_med, s_full.front(), t_med, s_tft.front(),
                               f_med / t_med, (1.0 - t_med / f_med) * 100.0, rel_err});
        }
        (void)sink;

        std::ostringstream title;
        title << "=== [3/3] Real Conv Benchmark (N = 2^21 reals, " << BATCHES << "x" << REPS << " interleaved) ===";
        print_bench_table(title.str(), "RealFull_med", "RealTFT_med", results);
    }
    // 10. 系数 <= 10000 的大规模实数卷积误差测试（N = 2^20 .. 2^23）
    struct ConvErrorStats
    {
        double max_abs_err = 0.0;
        double max_rel_err = 0.0;
        int64_t max_int_err = 0;

        // 记录最坏误差现场
        bool has_worst = false;
        bool worst_is_nonfinite = false;
        size_t worst_N = 0;
        size_t worst_n_out = 0;
        size_t worst_idx = 0;
        double worst_actual = 0.0;
        double worst_expected = 0.0;

        // 按偏差严重程度统计错误类型
        size_t err_nan_inf = 0; // NaN / Inf / 溢出
        size_t err_int_1 = 0;   // |Δ| == 1（舍入边界翻转）
        size_t err_int_2 = 0;   // |Δ| == 2（轻度放大）
        size_t err_int_ge3 = 0; // |Δ| >= 3（严重失真）

        // 按算法归属统计错误类型（有精确真值时使用）
        size_t err_trunc_only = 0;
        size_t err_full_only = 0;
        size_t err_both = 0;

        size_t total_trunc_wrong() const
        {
            return err_nan_inf + err_int_1 + err_int_2 + err_int_ge3;
        }

        void record_point(size_t N, size_t n_out, size_t idx, double actual, double expected, int64_t expected_i64)
        {
            if (!std::isfinite(actual) || std::abs(actual) > 9.0e18)
            {
                ++err_nan_inf;
                if (!worst_is_nonfinite)
                {
                    has_worst = true;
                    worst_is_nonfinite = true;
                    worst_N = N;
                    worst_n_out = n_out;
                    worst_idx = idx;
                    worst_actual = actual;
                    worst_expected = expected;
                    max_abs_err = std::numeric_limits<double>::quiet_NaN();
                }
                return;
            }

            const double abs_err = std::abs(actual - expected);
            if (!worst_is_nonfinite && (!has_worst || abs_err > max_abs_err))
            {
                has_worst = true;
                max_abs_err = abs_err;
                worst_N = N;
                worst_n_out = n_out;
                worst_idx = idx;
                worst_actual = actual;
                worst_expected = expected;
            }

            const int64_t actual_i64 = static_cast<int64_t>(std::llround(actual));
            const int64_t adiff = (actual_i64 >= expected_i64)
                                      ? (actual_i64 - expected_i64)
                                      : (expected_i64 - actual_i64);
            if (adiff > max_int_err)
            {
                max_int_err = adiff;
            }
            if (adiff == 1)
            {
                ++err_int_1;
            }
            else if (adiff == 2)
            {
                ++err_int_2;
            }
            else if (adiff >= 3)
            {
                ++err_int_ge3;
            }
        }

        void merge(const ConvErrorStats &o)
        {
            err_nan_inf += o.err_nan_inf;
            err_int_1 += o.err_int_1;
            err_int_2 += o.err_int_2;
            err_int_ge3 += o.err_int_ge3;
            err_trunc_only += o.err_trunc_only;
            err_full_only += o.err_full_only;
            err_both += o.err_both;
            max_int_err = std::max(max_int_err, o.max_int_err);

            if (std::isnan(o.max_rel_err))
            {
                max_rel_err = o.max_rel_err;
            }
            else if (!std::isnan(max_rel_err))
            {
                max_rel_err = std::max(max_rel_err, o.max_rel_err);
            }

            if (o.worst_is_nonfinite)
            {
                if (!worst_is_nonfinite)
                {
                    has_worst = true;
                    worst_is_nonfinite = true;
                    max_abs_err = o.max_abs_err;
                    worst_N = o.worst_N;
                    worst_n_out = o.worst_n_out;
                    worst_idx = o.worst_idx;
                    worst_actual = o.worst_actual;
                    worst_expected = o.worst_expected;
                }
            }
            else if (!worst_is_nonfinite && o.has_worst && (!has_worst || o.max_abs_err > max_abs_err))
            {
                has_worst = true;
                max_abs_err = o.max_abs_err;
                worst_N = o.worst_N;
                worst_n_out = o.worst_n_out;
                worst_idx = o.worst_idx;
                worst_actual = o.worst_actual;
                worst_expected = o.worst_expected;
            }
        }
    };

    inline void print_error_summary(const char *title, const ConvErrorStats &s, bool show_algo_split)
    {
        std::cout << "\n[" << title << " - Global Max Error & Error Type Summary]\n";
        std::cout << "  MaxAbsErr   : " << std::scientific << std::setprecision(4) << s.max_abs_err;
        if (s.has_worst)
        {
            std::cout << "  (at N=" << s.worst_N << ", n_out=" << s.worst_n_out << ", idx=" << s.worst_idx
                      << ", actual=" << std::fixed << std::setprecision(4) << s.worst_actual
                      << ", expected=" << s.worst_expected << ")";
        }
        std::cout << "\n";
        std::cout << "  MaxRelErr   : " << std::scientific << std::setprecision(4) << s.max_rel_err << "\n";
        std::cout << "  MaxIntErr   : " << s.max_int_err << "\n";
        std::cout << "  Error Types : Total=" << s.total_trunc_wrong()
                  << " | NaN/Inf=" << s.err_nan_inf
                  << " | |d|=1: " << s.err_int_1
                  << " | |d|=2: " << s.err_int_2
                  << " | |d|>=3: " << s.err_int_ge3 << "\n";
        if (show_algo_split)
        {
            std::cout << "  Algo Split  : TruncOnly=" << s.err_trunc_only
                      << " | FullOnly=" << s.err_full_only
                      << " | BothWrong=" << s.err_both << "\n";
        }
        std::cout << "\n";
    }

    // 10. 系数 <= 10000 的大规模实数卷积误差测试（N = 2^20 .. 2^23），打印最大误差并统计各类错误数量
    void test_real_conv_int10000_error()
    {
        constexpr size_t MAX_N = size_t(1) << 23;
        const double nan_val = std::numeric_limits<double>::quiet_NaN();

        std::vector<double> buf_a(MAX_N);
        std::vector<double> buf_b(MAX_N);
        std::vector<double> ref_full(MAX_N);
        std::vector<double> f, g;
        f.reserve(MAX_N / 2);
        g.reserve(MAX_N / 2);

        std::mt19937_64 rng(20261216ULL);
        std::uniform_int_distribution<int> dist(0, 10000);

        auto run_pair = [&](size_t N, size_t n_out, size_t nf, size_t ng)
        {
            // 1) 基准：完整长度 real_conv
            std::memcpy(buf_a.data(), f.data(), nf * sizeof(double));
            fill_zero(buf_a.data() + nf, buf_a.data() + N);
            std::memcpy(buf_b.data(), g.data(), ng * sizeof(double));
            fill_zero(buf_b.data() + ng, buf_b.data() + N);
            hint::transform::fft::real_conv(buf_a.data(), buf_b.data(), N);
            std::memcpy(ref_full.data(), buf_a.data(), n_out * sizeof(double));

            // 2) 待测：截断 real_conv_truncate（[n_out, N) 填 NaN 验证绝不误读）
            std::memcpy(buf_a.data(), f.data(), nf * sizeof(double));
            fill_zero(buf_a.data() + nf, buf_a.data() + n_out);
            std::fill(buf_a.begin() + n_out, buf_a.begin() + N, nan_val);

            std::memcpy(buf_b.data(), g.data(), ng * sizeof(double));
            fill_zero(buf_b.data() + ng, buf_b.data() + n_out);
            std::fill(buf_b.begin() + n_out, buf_b.begin() + N, nan_val);

            hint::transform::fft::real_conv_truncate(buf_a.data(), buf_b.data(), N, n_out);
        };

        // ======================== Test 1/2: 随机整数系数 [0, 10000] ========================
        std::cout << "=== [Error Test 1/2] Random Integer Coeffs in [0, 10000], N = 2^20 .. 2^23 ===\n";
        std::cout << std::left
                  << std::setw(7) << "N"
                  << std::setw(10) << "n_out"
                  << std::setw(8) << "t/N"
                  << std::setw(12) << "MaxAbsDiff"
                  << std::setw(11) << "RelErr"
                  << std::setw(10) << "MaxIntErr"
                  << std::setw(9) << "NaN/Inf"
                  << std::setw(9) << "|d|=1"
                  << std::setw(9) << "|d|=2"
                  << std::setw(9) << "|d|>=3"
                  << "\n"
                  << std::string(94, '-') << "\n";

        ConvErrorStats global_rand;
        for (int log_n = 20; log_n <= 23; ++log_n)
        {
            const size_t N = size_t(1) << log_n;
            const size_t HALF = N >> 1;
            const std::vector<size_t> test_points = {
                HALF + 1,
                HALF + 64,
                HALF + (HALF / 4),
                HALF + (HALF / 2),
                HALF + (HALF * 3) / 4,
                N - 4};

            for (size_t n_out : test_points)
            {
                const size_t nf = (n_out + 1) / 2;
                const size_t ng = n_out + 1 - nf;
                f.resize(nf);
                g.resize(ng);
                for (size_t i = 0; i < nf; ++i)
                {
                    f[i] = static_cast<double>(dist(rng));
                }
                for (size_t i = 0; i < ng; ++i)
                {
                    g[i] = static_cast<double>(dist(rng));
                }

                run_pair(N, n_out, nf, ng);

                ConvErrorStats st;
                double max_ref = 0.0;
                for (size_t i = 0; i < n_out; ++i)
                {
                    const double v_full = ref_full[i];
                    const double v_trunc = buf_a[i];
                    max_ref = std::max(max_ref, std::abs(v_full));
                    const int64_t ref_i64 = std::isfinite(v_full) ? static_cast<int64_t>(std::llround(v_full)) : 0;
                    st.record_point(N, n_out, i, v_trunc, v_full, ref_i64);
                }
                st.max_rel_err = st.worst_is_nonfinite
                                     ? nan_val
                                     : ((max_ref > 0.0) ? (st.max_abs_err / max_ref) : st.max_abs_err);
                global_rand.merge(st);

                std::string n_label = "2^" + std::to_string(log_n);
                std::cout << std::left
                          << std::setw(7) << n_label
                          << std::setw(10) << n_out
                          << std::fixed << std::setprecision(4) << std::setw(8) << (static_cast<double>(n_out) / N)
                          << std::scientific << std::setprecision(2)
                          << std::setw(12) << st.max_abs_err
                          << std::setw(11) << st.max_rel_err
                          << std::setw(10) << st.max_int_err
                          << std::setw(9) << st.err_nan_inf
                          << std::setw(9) << st.err_int_1
                          << std::setw(9) << st.err_int_2
                          << std::setw(9) << st.err_int_ge3
                          << "\n";
            }
        }
        print_error_summary("Test 1/2 Random [0,10000]", global_rand, false);

        // ======================== Test 2/2: 极值全 10000 vs 精确解析真值 ========================
        std::cout << "=== [Error Test 2/2] Worst-Case All-10000 Coeffs vs Exact Ground Truth ===\n";
        std::cout << std::left
                  << std::setw(7) << "N"
                  << std::setw(10) << "n_out"
                  << std::setw(12) << "FullMaxErr"
                  << std::setw(12) << "TruncMaxErr"
                  << std::setw(10) << "MaxIntErr"
                  << std::setw(8) << "NaN/Inf"
                  << std::setw(8) << "|d|=1"
                  << std::setw(8) << "|d|=2"
                  << std::setw(8) << "|d|>=3"
                  << std::setw(10) << "TruncOnly"
                  << std::setw(9) << "FullOnly"
                  << std::setw(9) << "Both"
                  << "\n"
                  << std::string(111, '-') << "\n";

        ConvErrorStats global_exact;
        double global_full_max_err = 0.0;
        for (int log_n = 20; log_n <= 23; ++log_n)
        {
            const size_t N = size_t(1) << log_n;
            const size_t HALF = N >> 1;
            for (size_t n_out : {HALF + 1, HALF + (HALF / 4), HALF + (HALF / 2), N - 4})
            {
                const size_t nf = (n_out + 1) / 2;
                const size_t ng = n_out + 1 - nf;
                f.assign(nf, 10000.0);
                g.assign(ng, 10000.0);

                run_pair(N, n_out, nf, ng);

                ConvErrorStats st;
                double full_max_err = 0.0;
                double max_exact = 0.0;

                for (size_t k = 0; k < n_out; ++k)
                {
                    const size_t lo = (k >= ng) ? (k - ng + 1) : 0;
                    const size_t hi = std::min(k, nf - 1);
                    const int64_t exact_i64 = static_cast<int64_t>(hi - lo + 1) * 100000000LL;
                    const double exact_d = static_cast<double>(exact_i64);
                    max_exact = std::max(max_exact, exact_d);

                    const double v_full = ref_full[k];
                    const double v_trunc = buf_a[k];

                    bool full_wrong = false;
                    if (!std::isfinite(v_full) || std::abs(v_full) > 9.0e18)
                    {
                        full_max_err = nan_val;
                        full_wrong = true;
                    }
                    else
                    {
                        if (!std::isnan(full_max_err))
                        {
                            full_max_err = std::max(full_max_err, std::abs(v_full - exact_d));
                        }
                        full_wrong = (static_cast<int64_t>(std::llround(v_full)) != exact_i64);
                    }

                    const size_t prev_wrong = st.total_trunc_wrong();
                    st.record_point(N, n_out, k, v_trunc, exact_d, exact_i64);
                    const bool trunc_wrong = (st.total_trunc_wrong() > prev_wrong);

                    if (trunc_wrong && full_wrong)
                    {
                        ++st.err_both;
                    }
                    else if (trunc_wrong)
                    {
                        ++st.err_trunc_only;
                    }
                    else if (full_wrong)
                    {
                        ++st.err_full_only;
                    }
                }

                st.max_rel_err = st.worst_is_nonfinite
                                     ? nan_val
                                     : ((max_exact > 0.0) ? (st.max_abs_err / max_exact) : st.max_abs_err);
                if (std::isnan(full_max_err))
                {
                    global_full_max_err = nan_val;
                }
                else if (!std::isnan(global_full_max_err))
                {
                    global_full_max_err = std::max(global_full_max_err, full_max_err);
                }
                global_exact.merge(st);

                std::string n_label = "2^" + std::to_string(log_n);
                std::cout << std::left
                          << std::setw(7) << n_label
                          << std::setw(10) << n_out
                          << std::scientific << std::setprecision(2)
                          << std::setw(12) << full_max_err
                          << std::setw(12) << st.max_abs_err
                          << std::setw(10) << st.max_int_err
                          << std::setw(8) << st.err_nan_inf
                          << std::setw(8) << st.err_int_1
                          << std::setw(8) << st.err_int_2
                          << std::setw(8) << st.err_int_ge3
                          << std::setw(10) << st.err_trunc_only
                          << std::setw(9) << st.err_full_only
                          << std::setw(9) << st.err_both
                          << "\n";
            }
        }

        std::cout << "\n  [RealFull Global MaxExactErr] : "
                  << std::scientific << std::setprecision(4) << global_full_max_err << "\n";
        print_error_summary("Test 2/2 All-10000 Exact", global_exact, true);
    }
} // namespace tft_test

#include "bind_cpu.hpp"
int main()
{
    try
    {
        bind_cpu(0);
        std::ios::sync_with_stdio(false);
        std::cout.tie(nullptr);

        if (!tft_test::run_correctness_suite())
        {
            return 1;
        }
        tft_test::run_bench_complex_L20_8seg(2);
        tft_test::run_bench_real_N21_8seg();
        tft_test::test_real_conv_int10000_error();
        std::cout << "ALL DONE.\n";
    }
    catch (const std::exception &ex)
    {
        std::cerr << ex.what() << "\n";
        return 1;
    }
    return 0;
}