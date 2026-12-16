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

    constexpr long double HINT_2PI_LD = 6.283185307179586476925286766559005768L;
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
                // void expand(size_t fft_len)
                // {
                //     size_t cur_len = table.size() * DIV / 4;
                //     if (fft_len <= cur_len)
                //     {
                //         return;
                //     }
                //     size_t new_len = fft_len * 4 / DIV;
                //     table.resize(new_len);
                //     for (size_t rank = cur_len * 2; rank <= fft_len; rank *= 2)
                //     {
                //         auto it = getBegin(rank), last_it = getBegin(rank / 2);
                //         Float theta = -HINT_2PI * factor / rank;
                //         C2 unit(std::cos(theta), std::sin(theta));
                //         size_t len = rank * 2 / DIV;
                //         for (auto end = it + len; it < end; it += 8, last_it += 4)
                //         {
                //             C2 omega0, omega1;
                //             omega0.load(last_it);
                //             omega1 = omega0.mul(unit);
                //             std::swap(omega0.real.x1, omega1.real.x0);
                //             std::swap(omega0.imag.x1, omega1.imag.x0);
                //             omega0.store(it);
                //             omega1.store(it + 4);
                //         }
                //     }
                // }

                // 1. 替换 FFTTable::expand：栈上 256 项 long double 分块建表（0 堆分配，全表 <= 0.5 ULP）
                void expand(size_t fft_len)
                {
                    size_t cur_len = table.size() * DIV / 4;
                    if (fft_len <= cur_len)
                    {
                        return;
                    }
                    size_t new_len = fft_len * 4 / DIV;
                    table.resize(new_len);

                    constexpr size_t BLK = 256;
                    long double lo_re[BLK], lo_im[BLK];

                    for (size_t rank = cur_len * 2; rank <= fft_len; rank *= 2)
                    {
                        Float *it = getBegin(rank);
                        const size_t n_complex = rank / DIV; // 该层复数总个数（偶数）
                        const long double theta = -HINT_2PI_LD * static_cast<long double>(factor) / static_cast<long double>(rank);

                        const size_t lo_lim = std::min(n_complex, BLK);
                        for (size_t j = 0; j < lo_lim; ++j)
                        {
                            const long double ang = theta * static_cast<long double>(j);
                            lo_re[j] = std::cos(ang);
                            lo_im[j] = std::sin(ang);
                        }

                        for (size_t base = 0; base < n_complex; base += BLK)
                        {
                            const long double ang_b = theta * static_cast<long double>(base);
                            const long double br = std::cos(ang_b);
                            const long double bi = std::sin(ang_b);
                            const size_t cnt = std::min(BLK, n_complex - base);
                            for (size_t j = 0; j < cnt; j += 2, it += 4)
                            {
                                const long double r0 = br * lo_re[j] - bi * lo_im[j];
                                const long double i0 = br * lo_im[j] + bi * lo_re[j];
                                const long double r1 = br * lo_re[j + 1] - bi * lo_im[j + 1];
                                const long double i1 = br * lo_im[j + 1] + bi * lo_re[j + 1];
                                it[0] = static_cast<Float>(r0);
                                it[1] = static_cast<Float>(r1);
                                it[2] = static_cast<Float>(i0);
                                it[3] = static_cast<Float>(i1);
                            }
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

                // 移入 FFT 类内，复用成员 table，避免每次重新构造 BinRevTableC2HP
                inline void real_dot_binrev2(Float in_out[], const Float in[], size_t float_len)
                {
                    assert(is_2pow(float_len) && float_len >= 16);
                    Float inv = Float(1) / float_len;
                    real_dot_binrev<2>(in_out, in, 16, inv);
                    inv = Float(0.25) / float_len;
                    const F2 invx = F2::from1(inv);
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

                inline void real_dot_binrev2_truncate(Float in_out[], const Float in[], size_t float_len, size_t conv_len)
                {
                    assert(is_2pow(float_len) && float_len >= 16);
                    assert(conv_len <= float_len && conv_len > float_len / 2 && conv_len % 4 == 0);
                    conv_len = std::min(conv_len, float_len / 4 * 3);
                    Float inv = Float(1) / float_len;
                    real_dot_binrev<2>(in_out, in, 16, inv);
                    inv = Float(0.25) / float_len;
                    const F2 invx = F2::from1(inv);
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

                inline void real_conv(Float *in_out1, Float *in2, size_t float_len)
                {
                    assert(is_2pow(float_len) && float_len >= 16);
                    assert(float_len <= FFT_MAX_LEN * 2);
                    dif<true>(in_out1, float_len);
                    if (in_out1 != in2)
                    {
                        dif<true>(in2, float_len);
                    }
                    real_dot_binrev2(in_out1, in2, float_len);
                    idit<true>(in_out1, float_len);
                }

                inline void real_conv_truncate(Float *in_out1, Float *in2, size_t float_len, size_t conv_len)
                {
                    assert(is_2pow(float_len) && float_len >= 16);
                    assert(float_len <= FFT_MAX_LEN * 2);
                    assert(conv_len > 0 && conv_len <= float_len);
                    const size_t valid_len = conv_len;
                    if (conv_len <= float_len / 2)
                    {
                        float_len = std::max<size_t>(16, int_ceil2(conv_len));
                    }
                    const size_t block = std::max<size_t>(4, float_len / 32);
                    conv_len = (conv_len <= float_len / 2)
                                   ? float_len // 兜底 float_len == 16 && conv_len <= 8
                                   : std::min(((conv_len + block - 1) / block) * block, float_len);
                    fill_zero(in_out1 + valid_len, in_out1 + conv_len);
                    if (in_out1 != in2)
                    {
                        fill_zero(in2 + valid_len, in2 + conv_len);
                    }
                    if (conv_len == float_len)
                    {
                        real_conv(in_out1, in2, float_len);
                        return;
                    }
                    expand(float_len);
                    difTruncateRealTop<true>(in_out1, float_len, conv_len);
                    if (in_out1 != in2)
                    {
                        difTruncateRealTop<true>(in2, float_len, conv_len);
                    }
                    real_dot_binrev2_truncate(in_out1, in2, float_len, conv_len);
                    iditTruncateTop<true>(in_out1, float_len, conv_len);
                    const size_t half = float_len / 2;
                    if (valid_len > half && conv_len > valid_len)
                    {
                        for (size_t k = valid_len - half; k < conv_len - half; ++k)
                        {
                            in_out1[k] += in_out1[k + half];
                        }
                    }
                }
                // O(1) 额外内存的去均值截断实数卷积（无需 pref_a / pref_b）
                // f, g 不得与 buf_a, buf_b 重叠；out 允许直接复用 buf_a（out == buf_a）
                template <bool ROUND_MEAN = false>
                inline void real_conv_truncate_dc(const Float *f, size_t nf,
                                                  const Float *g, size_t ng,
                                                  Float *buf_a, Float *buf_b,
                                                  size_t float_len, Float *out)
                {
                    if (nf == 0 || ng == 0)
                    {
                        return;
                    }
                    const size_t n_out = nf + ng - 1;
                    assert(is_2pow(float_len) && float_len >= 16 && n_out <= float_len);

                    long double sum_a = 0.0L;
                    for (size_t i = 0; i < nf; ++i)
                    {
                        sum_a += f[i];
                    }
                    Float mean_a = static_cast<Float>(sum_a / static_cast<long double>(nf));
                    if constexpr (ROUND_MEAN)
                    {
                        mean_a = std::round(mean_a);
                    }

                    for (size_t i = 0; i < nf; ++i)
                    {
                        buf_a[i] = f[i] - mean_a;
                    }
                    fill_zero(buf_a + nf, buf_a + n_out);

                    if (f == g && nf == ng)
                    {
                        real_conv_truncate(buf_a, buf_a, float_len, n_out);

                        const long double ma = mean_a, ma2 = ma * ma, two_ma = 2.0L * ma;
                        long double win_a = 0.0L;
                        size_t cnt = 0;
                        for (size_t k = 0; k < n_out; ++k)
                        {
                            if (k < nf)
                            {
                                win_a += static_cast<long double>(f[k]) - ma;
                                ++cnt;
                            }
                            if (k >= nf)
                            {
                                win_a -= static_cast<long double>(f[k - nf]) - ma;
                                --cnt;
                            }
                            out[k] = static_cast<Float>(static_cast<long double>(buf_a[k]) + two_ma * win_a + ma2 * cnt);
                        }
                        return;
                    }

                    long double sum_b = 0.0L;
                    for (size_t j = 0; j < ng; ++j)
                    {
                        sum_b += g[j];
                    }
                    Float mean_b = static_cast<Float>(sum_b / static_cast<long double>(ng));
                    if constexpr (ROUND_MEAN)
                    {
                        mean_b = std::round(mean_b);
                    }

                    for (size_t j = 0; j < ng; ++j)
                    {
                        buf_b[j] = g[j] - mean_b;
                    }
                    fill_zero(buf_b + ng, buf_b + n_out);

                    real_conv_truncate(buf_a, buf_b, float_len, n_out);

                    // O(1) 滑动窗口恢复直流分量（0 额外数组）
                    const long double ma = mean_a, mb = mean_b, mab = ma * mb;
                    long double win_a = 0.0L, win_b = 0.0L;
                    size_t cnt = 0;
                    for (size_t k = 0; k < n_out; ++k)
                    {
                        if (k < nf)
                        {
                            win_a += static_cast<long double>(f[k]) - ma;
                            ++cnt;
                        }
                        if (k >= ng)
                        {
                            win_a -= static_cast<long double>(f[k - ng]) - ma;
                            --cnt;
                        }
                        if (k < ng)
                        {
                            win_b += static_cast<long double>(g[k]) - mb;
                        }
                        if (k >= nf)
                        {
                            win_b -= static_cast<long double>(g[k - nf]) - mb;
                        }
                        out[k] = static_cast<Float>(static_cast<long double>(buf_a[k]) + mb * win_a + ma * win_b + mab * cnt);
                    }
                }
                // 懒加载全局实例（按需构造，且头文件安全）

            private:
                Table table1, table3;
                BinRevTableC2HP<Float> table{31, 32};
            };
            template <typename Float>
            inline FFT<Float> &get_fft()
            {
                static FFT<Float> inst;
                return inst;
            }
        }
    }
}

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tft_test
{
    using hint::Complex2;
    using hint::fill_zero;
    using hint::int_ceil2;
    using hint::transform::fft::FFT;

    constexpr double QNAN = std::numeric_limits<double>::quiet_NaN();

    // ==================== 统计与校验辅助类 ====================
    class Suite
    {
    public:
        Suite(const char *name, double tol) : name_(name), tol_(tol) {}

        void check(double err)
        {
            ++total_;
            if (std::isnan(err))
                worst_ = QNAN;
            else if (!std::isnan(worst_))
                worst_ = std::max(worst_, err);
            if (std::isnan(err) || err > tol_)
                ++fail_;
        }

        bool report() const
        {
            std::printf("  %-28s | cases:%5zu | fail:%4zu | worst_err: %.2e\n",
                        name_, total_, fail_, worst_);
            return fail_ == 0;
        }

    private:
        const char *name_;
        double tol_;
        double worst_ = 0.0;
        size_t total_ = 0;
        size_t fail_ = 0;
    };

    class ErrStats
    {
    public:
        void add(double actual, double expected, int64_t exp_i64)
        {
            if (!std::isfinite(actual) || std::abs(actual) > 9.0e18)
            {
                ++nan_inf_;
                max_abs_ = QNAN;
                return;
            }
            if (!std::isnan(max_abs_))
                max_abs_ = std::max(max_abs_, std::abs(actual - expected));

            const int64_t ai = static_cast<int64_t>(std::llround(actual));
            const int64_t d = (ai >= exp_i64) ? (ai - exp_i64) : (exp_i64 - ai);
            max_int_ = std::max(max_int_, d);
            if (d == 1)
                ++d1_;
            else if (d == 2)
                ++d2_;
            else if (d >= 3)
                ++d3p_;
        }

        void merge(const ErrStats &o)
        {
            if (std::isnan(o.max_abs_))
                max_abs_ = QNAN;
            else if (!std::isnan(max_abs_))
                max_abs_ = std::max(max_abs_, o.max_abs_);
            max_int_ = std::max(max_int_, o.max_int_);
            nan_inf_ += o.nan_inf_;
            d1_ += o.d1_;
            d2_ += o.d2_;
            d3p_ += o.d3p_;
        }

        double max_abs() const { return max_abs_; }
        size_t wrong() const { return nan_inf_ + d1_ + d2_ + d3p_; }

        void print(const char *tag) const
        {
            std::printf("  %-6s | MaxAbs: %.3e | MaxInt: %lld | Wrong:%zu (NaN:%zu, |d|=1:%zu, |d|=2:%zu, |d|>=3:%zu)\n",
                        tag, max_abs_, static_cast<long long>(max_int_), wrong(), nan_inf_, d1_, d2_, d3p_);
        }

    private:
        double max_abs_ = 0.0;
        int64_t max_int_ = 0;
        size_t nan_inf_ = 0, d1_ = 0, d2_ = 0, d3p_ = 0;
    };

    // ==================== 测试阶段抽象基类 ====================
    class FFTTestStage
    {
    public:
        FFTTestStage(FFT<double> &fft, uint64_t seed) : fft_(fft), rng_(seed) {}
        virtual ~FFTTestStage() = default;
        virtual bool run() = 0;

    protected:
        static void upd_max(double &dst, double v)
        {
            if (std::isnan(v))
                dst = QNAN;
            else if (!std::isnan(dst))
                dst = std::max(dst, v);
        }

        std::vector<double> rand_vec(size_t n, double lo = -1.0, double hi = 1.0)
        {
            std::uniform_real_distribution<double> dist(lo, hi);
            std::vector<double> v(n);
            for (double &x : v)
                x = dist(rng_);
            return v;
        }

        static double rel_err(const double *a, const double *ref, size_t n, double scale = 1.0)
        {
            double diff = 0.0, norm = 0.0;
            for (size_t i = 0; i < n; ++i)
            {
                if (std::isnan(a[i]) || std::isnan(ref[i]))
                    return QNAN;
                diff = std::max(diff, std::abs(a[i] * scale - ref[i]));
                norm = std::max(norm, std::abs(ref[i]));
            }
            return norm > 0.0 ? diff / norm : diff;
        }

        // 多实现交错批计时，返回各实现单次调用中位数耗时（ms）
        template <typename... Fns>
        static std::array<double, sizeof...(Fns)> bench_interleaved(int batches, int reps, Fns &&...fns)
        {
            using Clock = std::chrono::steady_clock;
            constexpr size_t K = sizeof...(Fns);
            std::array<std::vector<double>, K> samples;
            for (auto &v : samples)
                v.resize(batches);

            volatile double sink = 0.0;
            for (int b = 0; b < batches; ++b)
            {
                size_t idx = 0;
                (([&]
                  {
                     auto t0 = Clock::now();
                     for (int r = 0; r < reps; ++r)
                         sink = fns();
                     samples[idx++][b] = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / reps; }()),
                 ...);
            }
            (void)sink;

            std::array<double, K> med{};
            for (size_t i = 0; i < K; ++i)
            {
                std::sort(samples[i].begin(), samples[i].end());
                med[i] = samples[i][batches / 2];
            }
            return med;
        }

        FFT<double> &fft_;
        std::mt19937_64 rng_;
    };

    // ==================== [Stage 1] 复数卷积：正确性 + 截断性能提升 ====================
    class ComplexConvStage final : public FFTTestStage
    {
    public:
        using FFTTestStage::FFTTestStage;

        bool run() override
        {
            std::printf("=== [Stage 1/3] Complex Convolution: Correctness & TFT Speedup ===\n");
            if (!verify_correctness())
            {
                std::printf("  [FAILED] Complex correctness failed, skip benchmark.\n\n");
                return false;
            }
            run_benchmark();
            return true;
        }

    private:
        template <bool RIRI>
        bool verify_top()
        {
            Suite s_dif(RIRI ? "difTruncateTop<true>" : "difTruncateTop<false>", 1e-11);
            Suite s_idit(RIRI ? "iditTruncateTop<true>" : "iditTruncateTop<false>", 1e-10);

            for (size_t n : {size_t(8), size_t(16), size_t(32), size_t(64),
                             size_t(128), size_t(256), size_t(1024), size_t(4096)})
            {
                const double inv = 1.0 / static_cast<double>(n / 2);
                for (size_t v = n / 2 + 4; v <= n; v += 4)
                {
                    auto src = rand_vec(v);
                    std::vector<double> ref(n, 0.0), out(n, QNAN);
                    std::copy(src.begin(), src.end(), ref.begin());
                    fft_.template dif<RIRI>(ref.data(), n);

                    std::copy(src.begin(), src.end(), out.begin());
                    fft_.template difTruncateTop<RIRI>(out.data(), n, v);
                    s_dif.check(rel_err(out.data(), ref.data(), v));

                    out.assign(n, QNAN);
                    std::copy(ref.begin(), ref.begin() + v, out.begin());
                    fft_.template iditTruncateTop<RIRI>(out.data(), n, v);
                    s_idit.check(rel_err(out.data(), src.data(), v, inv));
                }
            }
            bool ok = true;
            ok &= s_dif.report();
            ok &= s_idit.report();
            return ok;
        }

        void run_complex_conv(const std::vector<double> &f, const std::vector<double> &g,
                              std::vector<double> &bA, std::vector<double> &bB,
                              double *out, size_t flen, size_t n_out, bool trunc)
        {
            const size_t vlen = trunc ? ((n_out + 1) & ~size_t(1)) * 2 : flen;
            std::memcpy(bA.data(), f.data(), f.size() * sizeof(double));
            fill_zero(bA.data() + f.size(), bA.data() + vlen);
            std::memcpy(bB.data(), g.data(), g.size() * sizeof(double));
            fill_zero(bB.data() + g.size(), bB.data() + vlen);

            if (trunc)
            {
                fft_.template difTruncateTop<true>(bA.data(), flen, vlen);
                fft_.template difTruncateTop<true>(bB.data(), flen, vlen);
            }
            else
            {
                fft_.template dif<true>(bA.data(), flen);
                fft_.template dif<true>(bB.data(), flen);
            }

            const double inv = 1.0 / static_cast<double>(flen / 2);
            auto *ca = reinterpret_cast<Complex2<double> *>(bA.data());
            const auto *cb = reinterpret_cast<const Complex2<double> *>(bB.data());
            for (size_t i = 0; i < vlen / 4; ++i)
                ca[i] = ca[i].mul(cb[i]) * inv;

            if (trunc)
                fft_.template iditTruncateTop<true>(bA.data(), flen, vlen);
            else
                fft_.template idit<true>(bA.data(), flen);

            std::memcpy(out, bA.data(), n_out * 2 * sizeof(double));
        }

        bool verify_correctness()
        {
            fft_.expand(size_t(1) << 16);
            Suite s_dif("difTruncate", 1e-11);
            Suite s_idit("iditTruncate (mixed)", 1e-10);
            Suite s_conv("tft_complex_conv (e2e)", 1e-10);

            for (size_t n : {size_t(4), size_t(8), size_t(16), size_t(32),
                             size_t(64), size_t(128), size_t(256), size_t(1024)})
            {
                const double scale = static_cast<double>(n / 2), inv = 1.0 / scale;
                for (size_t v = 4; v <= n; v += 4)
                {
                    auto src = rand_vec(n), ref = src, out = src;
                    fft_.template dif<false>(ref.data(), n);
                    fft_.difTruncate(out.data(), n, v);
                    s_dif.check(rel_err(out.data(), ref.data(), v));

                    std::copy(ref.begin(), ref.begin() + v, out.begin());
                    for (size_t i = v; i < n; ++i)
                        out[i] = src[i] * scale;
                    fft_.iditTruncate(out.data(), n, v);
                    s_idit.check(rel_err(out.data(), src.data(), v, inv));
                }
            }

            for (auto [nA, nB] : std::vector<std::pair<size_t, size_t>>{
                     {1, 17}, {17, 1}, {5, 4}, {9, 8}, {17, 16}, {37, 193}, {65, 64}, {129, 128}, {300, 300}, {513, 512}})
            {
                const size_t n_out = nA + nB - 1;
                const size_t vlen = ((n_out + 1) & ~size_t(1)) * 2;
                const size_t flen = std::max<size_t>(8, int_ceil2(vlen));
                auto a = rand_vec(nA * 2), b = rand_vec(nB * 2);

                std::vector<double> ref(n_out * 2, 0.0), out(n_out * 2), bA(flen, QNAN), bB(flen, QNAN);
                for (size_t i = 0; i < nA; ++i)
                    for (size_t j = 0; j < nB; ++j)
                    {
                        ref[2 * (i + j)] += a[2 * i] * b[2 * j] - a[2 * i + 1] * b[2 * j + 1];
                        ref[2 * (i + j) + 1] += a[2 * i] * b[2 * j + 1] + a[2 * i + 1] * b[2 * j];
                    }

                run_complex_conv(a, b, bA, bB, out.data(), flen, n_out, true);
                s_conv.check(rel_err(out.data(), ref.data(), n_out * 2));
            }

            bool ok = true;
            ok &= s_dif.report();
            ok &= verify_top<false>();
            ok &= verify_top<true>();
            ok &= s_idit.report();
            ok &= s_conv.report();
            return ok;
        }

        void run_benchmark()
        {
            constexpr size_t L = size_t(1) << 20, H = L >> 1, STEP = H >> 3, FLEN = L * 2;
            fft_.expand(FLEN);
            std::vector<double> bA(FLEN), bB(FLEN), oF(FLEN), oT(FLEN);

            // Warmup
            {
                auto wf = rand_vec((H / 2 + 1) * 2), wg = rand_vec((H / 2 + 1) * 2);
                for (int i = 0; i < 2; ++i)
                {
                    run_complex_conv(wf, wg, bA, bB, oF.data(), FLEN, H + 1, false);
                    run_complex_conv(wf, wg, bA, bB, oT.data(), FLEN, H + 1, true);
                }
            }

            std::printf("\n  [Complex Conv Benchmark: L = 2^20 complex, 9x5 interleaved]\n");
            std::printf("  %-4s %-9s %-7s %-11s %-11s %-8s %-7s %-9s\n",
                        "Pt", "n_out", "t/L", "Full_med", "TFT_med", "Speedup", "Saved", "RelErr");
            std::printf("  %s\n", std::string(72, '-').c_str());

            for (size_t seg = 0; seg <= 8; ++seg)
            {
                const size_t n_out = (seg == 0) ? (H + 1) : (H + seg * STEP);
                const size_t nf = (n_out + 1) / 2, ng = n_out + 1 - nf;
                auto f = rand_vec(nf * 2), g = rand_vec(ng * 2);

                run_complex_conv(f, g, bA, bB, oF.data(), FLEN, n_out, false);
                run_complex_conv(f, g, bA, bB, oT.data(), FLEN, n_out, true);
                const double err = rel_err(oT.data(), oF.data(), n_out * 2);
                if (std::isnan(err) || err > 1e-9)
                    throw std::runtime_error("Complex bench accuracy failed at n_out=" + std::to_string(n_out));

                auto [fm, tm] = bench_interleaved(
                    9, 5,
                    [&]
                    { run_complex_conv(f, g, bA, bB, oF.data(), FLEN, n_out, false); return oF[0]; },
                    [&]
                    { run_complex_conv(f, g, bA, bB, oT.data(), FLEN, n_out, true); return oT[0]; });

                std::printf("  %-4zu %-9zu %-7.4f %7.3f ms  %7.3f ms  %6.2fx  %5.1f%%  %.2e\n",
                            seg, n_out, static_cast<double>(n_out) / L,
                            fm, tm, fm / tm, (1.0 - tm / fm) * 100.0, err);
            }
            std::printf("\n");
        }
    };

    // ==================== [Stage 2] 实数卷积：两种截断算法正确性 + 性能提升 ====================
    class RealConvStage final : public FFTTestStage
    {
    public:
        using FFTTestStage::FFTTestStage;

        bool run() override
        {
            std::printf("=== [Stage 2/3] Real Convolution (Trunc vs DC): Correctness & Speedup ===\n");
            if (!verify_correctness())
            {
                std::printf("  [FAILED] Real correctness failed, skip benchmark.\n\n");
                return false;
            }
            run_benchmark();
            return true;
        }

    private:
        template <bool RIRI>
        bool verify_real_top()
        {
            Suite s(RIRI ? "difTruncateRealTop<true>" : "difTruncateRealTop<false>", 1e-11);
            for (size_t n : {size_t(16), size_t(32), size_t(64), size_t(128),
                             size_t(256), size_t(1024), size_t(4096)})
            {
                for (size_t v = n / 2 + 4; v <= n; v += 4)
                {
                    auto src = rand_vec(v);
                    std::vector<double> ref(n, 0.0), out(n, QNAN);
                    std::copy(src.begin(), src.end(), ref.begin());
                    fft_.template dif<RIRI>(ref.data(), n);

                    std::copy(src.begin(), src.end(), out.begin());
                    fft_.template difTruncateRealTop<RIRI>(out.data(), n, v);

                    double e = 0.0;
                    if (v <= n * 3 / 4)
                    {
                        const size_t sh = v - n / 2;
                        upd_max(e, rel_err(out.data(), ref.data(), v));
                        upd_max(e, rel_err(out.data() + n - sh, ref.data() + n - sh, sh));
                    }
                    else
                    {
                        e = rel_err(out.data(), ref.data(), n);
                    }
                    s.check(e);
                }
            }
            return s.report();
        }

        bool verify_correctness()
        {
            fft_.expand(size_t(1) << 16);
            Suite s_tail("difTruncateTail", 1e-11);
            Suite s_dot("real_dot_binrev2_truncate", 1e-11);
            Suite s_trunc("real_conv_truncate (e2e+sq)", 1e-10);
            Suite s_dc("real_conv_truncate_dc (e2e)", 1e-10);

            for (size_t n : {size_t(8), size_t(16), size_t(32), size_t(64),
                             size_t(128), size_t(256), size_t(1024)})
            {
                for (size_t v = 4; v <= n; v += 4)
                {
                    auto src = rand_vec(n), ref = src, out = src;
                    fft_.template dif<false>(ref.data(), n);
                    fft_.difTruncateTail(out.data(), n, v);
                    s_tail.check(rel_err(out.data() + n - v, ref.data() + n - v, v));

                    if (n >= 16 && v > n / 2)
                    {
                        auto a = rand_vec(n), b = rand_vec(n);
                        fft_.template dif<true>(a.data(), n);
                        fft_.template dif<true>(b.data(), n);
                        auto ref_a = a, ta = a, tb = b;
                        fft_.real_dot_binrev2(ref_a.data(), b.data(), n);
                        if (v < n * 3 / 4)
                        {
                            const size_t gap_end = n - (v - n / 2);
                            std::fill(ta.begin() + v, ta.begin() + gap_end, QNAN);
                            std::fill(tb.begin() + v, tb.begin() + gap_end, QNAN);
                        }
                        fft_.real_dot_binrev2_truncate(ta.data(), tb.data(), n, v);
                        s_dot.check(rel_err(ta.data(), ref_a.data(), v));
                    }
                }
            }

            for (auto [nA, nB] : std::vector<std::pair<size_t, size_t>>{
                     {1, 17}, {17, 1}, {7, 6}, {9, 9}, {16, 16}, {37, 193}, {193, 37}, {65, 64}, {129, 128}, {300, 300}, {513, 512}})
            {
                const size_t n_out = nA + nB - 1;
                const size_t flen = std::max<size_t>(16, int_ceil2(n_out));
                const bool eq = (nA == nB);
                auto a = rand_vec(nA, 5000.0, 5001.0);
                auto b = eq ? a : rand_vec(nB, 5000.0, 5001.0);

                std::vector<double> ref(n_out, 0.0), bA(flen, QNAN), bB(flen, QNAN);
                for (size_t i = 0; i < nA; ++i)
                    for (size_t j = 0; j < nB; ++j)
                        ref[i + j] += a[i] * b[j];

                // 算法 1：real_conv_truncate
                std::copy(a.begin(), a.end(), bA.begin());
                fill_zero(bA.data() + nA, bA.data() + n_out);
                if (eq)
                {
                    fft_.real_conv_truncate(bA.data(), bA.data(), flen, n_out);
                }
                else
                {
                    std::copy(b.begin(), b.end(), bB.begin());
                    fill_zero(bB.data() + nB, bB.data() + n_out);
                    fft_.real_conv_truncate(bA.data(), bB.data(), flen, n_out);
                }
                s_trunc.check(rel_err(bA.data(), ref.data(), n_out));

                // 算法 2：real_conv_truncate_dc（原地 out == bA）
                const double *pg = eq ? a.data() : b.data();
                bA.assign(flen, QNAN), bB.assign(flen, QNAN);
                fft_.template real_conv_truncate_dc<false>(a.data(), nA, pg, nB, bA.data(), bB.data(), flen, bA.data());
                s_dc.check(rel_err(bA.data(), ref.data(), n_out));

                bA.assign(flen, QNAN), bB.assign(flen, QNAN);
                fft_.template real_conv_truncate_dc<true>(a.data(), nA, pg, nB, bA.data(), bB.data(), flen, bA.data());
                s_dc.check(rel_err(bA.data(), ref.data(), n_out));
            }

            bool ok = true;
            ok &= s_tail.report();
            ok &= verify_real_top<false>();
            ok &= verify_real_top<true>();
            ok &= s_dot.report();
            ok &= s_trunc.report();
            ok &= s_dc.report();
            return ok;
        }

        void run_benchmark()
        {
            constexpr size_t N = size_t(1) << 21, H = N >> 1, STEP = H >> 3;
            fft_.expand(N);
            std::vector<double> bA(N), bB(N), oF(N), oT(N), oD(N);

            auto run_full = [&](const std::vector<double> &f, const std::vector<double> &g, size_t n_out) -> double
            {
                std::memcpy(bA.data(), f.data(), f.size() * sizeof(double));
                fill_zero(bA.data() + f.size(), bA.data() + N);
                std::memcpy(bB.data(), g.data(), g.size() * sizeof(double));
                fill_zero(bB.data() + g.size(), bB.data() + N);
                fft_.real_conv(bA.data(), bB.data(), N);
                std::memcpy(oF.data(), bA.data(), n_out * sizeof(double));
                return oF[0];
            };
            auto run_trunc = [&](const std::vector<double> &f, const std::vector<double> &g, size_t n_out) -> double
            {
                std::memcpy(bA.data(), f.data(), f.size() * sizeof(double));
                fill_zero(bA.data() + f.size(), bA.data() + n_out);
                std::memcpy(bB.data(), g.data(), g.size() * sizeof(double));
                fill_zero(bB.data() + g.size(), bB.data() + n_out);
                fft_.real_conv_truncate(bA.data(), bB.data(), N, n_out);
                std::memcpy(oT.data(), bA.data(), n_out * sizeof(double));
                return oT[0];
            };
            auto run_dc = [&](const std::vector<double> &f, const std::vector<double> &g) -> double
            {
                fft_.template real_conv_truncate_dc<false>(
                    f.data(), f.size(), g.data(), g.size(), bA.data(), bB.data(), N, oD.data());
                return oD[0];
            };

            // Warmup
            {
                auto wf = rand_vec(H / 2 + 1), wg = rand_vec(H / 2 + 1);
                for (int i = 0; i < 2; ++i)
                {
                    run_full(wf, wg, H + 1);
                    run_trunc(wf, wg, H + 1);
                    run_dc(wf, wg);
                }
            }

            std::printf("\n  [Real Conv Benchmark: N = 2^21 reals, 9x5 interleaved]\n");
            std::printf("  %-4s %-9s %-7s %-11s %-11s %-8s %-11s %-8s\n",
                        "Pt", "n_out", "t/N", "Full_med", "Trunc_med", "TrncSpd", "DC_med", "DCSpd");
            std::printf("  %s\n", std::string(74, '-').c_str());

            for (size_t seg = 0; seg <= 8; ++seg)
            {
                const size_t n_out = (seg == 0) ? (H + 1) : (H + seg * STEP);
                const size_t nf = (n_out + 1) / 2, ng = n_out + 1 - nf;
                auto f = rand_vec(nf), g = rand_vec(ng);

                run_full(f, g, n_out);
                run_trunc(f, g, n_out);
                run_dc(f, g);
                const double eT = rel_err(oT.data(), oF.data(), n_out);
                const double eD = rel_err(oD.data(), oF.data(), n_out);
                if (std::isnan(eT) || eT > 1e-9 || std::isnan(eD) || eD > 1e-9)
                    throw std::runtime_error("Real bench accuracy failed at n_out=" + std::to_string(n_out));

                auto [fm, tm, dm] = bench_interleaved(
                    9, 5,
                    [&]
                    { return run_full(f, g, n_out); },
                    [&]
                    { return run_trunc(f, g, n_out); },
                    [&]
                    { return run_dc(f, g); });

                std::printf("  %-4zu %-9zu %-7.4f %7.3f ms  %7.3f ms  %6.2fx  %7.3f ms  %6.2fx\n",
                            seg, n_out, static_cast<double>(n_out) / N,
                            fm, tm, fm / tm, dm, fm / dm);
            }
            std::printf("\n");
        }
    };

    // ==================== [Stage 3] 两种截断实数卷积误差对比（N = 2^20 .. 2^23） ====================
    class ErrorComparisonStage final : public FFTTestStage
    {
    public:
        using FFTTestStage::FFTTestStage;

        bool run() override
        {
            std::printf("=== [Stage 3/3] Error Comparison: real_conv vs real_conv_truncate vs real_conv_truncate_dc ===\n");
            constexpr size_t MAX_N = size_t(1) << 23;
            fft_.expand(MAX_N);

            std::vector<double> bA(MAX_N), bB(MAX_N), refF(MAX_N), outT(MAX_N), f, g;
            f.reserve(MAX_N / 2);
            g.reserve(MAX_N / 2);

            run_pattern(Pattern::Random, "[3.1] Random [0,10000] (Rounding Error vs Full-Round)", bA, bB, refF, outT, f, g);
            run_pattern(Pattern::All10000, "[3.2] All-10000 Coeffs (vs Exact Ground Truth)", bA, bB, refF, outT, f, g);
            run_pattern(Pattern::StepWave, "[3.3] Step-Wave Half-0/Half-10000 (vs Exact, incl. Self-Conv SQ)", bA, bB, refF, outT, f, g);
            std::printf("\n");
            return true;
        }

    private:
        enum class Pattern
        {
            Random,
            All10000,
            StepWave
        };

        void fill_inputs(Pattern pat, size_t nf, size_t ng,
                         std::vector<double> &f, std::vector<double> &g)
        {
            f.resize(nf);
            g.resize(ng);
            if (pat == Pattern::Random)
            {
                std::uniform_int_distribution<int> idist(0, 10000);
                for (double &x : f)
                    x = static_cast<double>(idist(rng_));
                for (double &x : g)
                    x = static_cast<double>(idist(rng_));
            }
            else if (pat == Pattern::All10000)
            {
                f.assign(nf, 10000.0);
                g.assign(ng, 10000.0);
            }
            else
            {
                const size_t hf = nf / 2, hg = ng / 2;
                for (size_t i = 0; i < nf; ++i)
                    f[i] = (i < hf) ? 0.0 : 10000.0;
                for (size_t j = 0; j < ng; ++j)
                    g[j] = (j < hg) ? 0.0 : 10000.0;
            }
        }

        static int64_t expected_value(Pattern pat, size_t k, size_t nf, size_t ng, double full_val)
        {
            if (pat == Pattern::Random)
                return std::isfinite(full_val) ? static_cast<int64_t>(std::llround(full_val)) : 0;
            if (pat == Pattern::All10000)
            {
                const size_t lo = (k >= ng) ? (k - ng + 1) : 0;
                const size_t hi = std::min(k, nf - 1);
                return static_cast<int64_t>(hi - lo + 1) * 100000000LL;
            }
            const int64_t ik = static_cast<int64_t>(k);
            const int64_t lo = std::max<int64_t>(static_cast<int64_t>(nf / 2), ik - static_cast<int64_t>(ng) + 1);
            const int64_t hi = std::min<int64_t>(static_cast<int64_t>(nf) - 1, ik - static_cast<int64_t>(ng / 2));
            return (lo <= hi ? hi - lo + 1 : 0) * 100000000LL;
        }

        void run_pattern(Pattern pat, const char *title,
                         std::vector<double> &bA, std::vector<double> &bB,
                         std::vector<double> &refF, std::vector<double> &outT,
                         std::vector<double> &f, std::vector<double> &g)
        {
            std::printf("\n%s\n", title);
            std::printf("%-5s %-9s %-3s | %-10s %-10s %-10s | %-7s %-7s %-7s\n",
                        "N", "n_out", "Mod", "FullErr", "TruncErr", "DCErr", "FullWrg", "TrncWrg", "DCWrg");
            std::printf("%s\n", std::string(78, '-').c_str());

            ErrStats gF, gT, gDC;
            for (int log_n = 20; log_n <= 23; ++log_n)
            {
                const size_t N = size_t(1) << log_n, H = N >> 1;
                const std::vector<std::pair<size_t, bool>> pts = {
                    {H + 1, pat == Pattern::StepWave},
                    {H + (N >> 4) - 1, pat == Pattern::StepWave},
                    {H + (N >> 3), false},
                    {H + (N >> 2), false},
                    {N - 4, false}};

                for (auto [n_out, sq] : pts)
                {
                    const size_t nf = (n_out + 1) / 2, ng = n_out + 1 - nf;
                    fill_inputs(pat, nf, ng, f, g);
                    const double *pg = sq ? f.data() : g.data();

                    // 1) Full 基准
                    std::memcpy(bA.data(), f.data(), nf * sizeof(double));
                    fill_zero(bA.data() + nf, bA.data() + N);
                    if (sq)
                    {
                        fft_.real_conv(bA.data(), bA.data(), N);
                    }
                    else
                    {
                        std::memcpy(bB.data(), pg, ng * sizeof(double));
                        fill_zero(bB.data() + ng, bB.data() + N);
                        fft_.real_conv(bA.data(), bB.data(), N);
                    }
                    std::memcpy(refF.data(), bA.data(), n_out * sizeof(double));

                    // 2) Trunc（[n_out, N) 填 NaN）
                    std::memcpy(bA.data(), f.data(), nf * sizeof(double));
                    fill_zero(bA.data() + nf, bA.data() + n_out);
                    std::fill(bA.begin() + n_out, bA.begin() + N, QNAN);
                    if (sq)
                    {
                        fft_.real_conv_truncate(bA.data(), bA.data(), N, n_out);
                    }
                    else
                    {
                        std::memcpy(bB.data(), pg, ng * sizeof(double));
                        fill_zero(bB.data() + ng, bB.data() + n_out);
                        std::fill(bB.begin() + n_out, bB.begin() + N, QNAN);
                        fft_.real_conv_truncate(bA.data(), bB.data(), N, n_out);
                    }
                    std::memcpy(outT.data(), bA.data(), n_out * sizeof(double));

                    // 3) DC 原地输出（全表填 NaN）
                    std::fill(bA.begin(), bA.begin() + N, QNAN);
                    std::fill(bB.begin(), bB.begin() + N, QNAN);
                    fft_.template real_conv_truncate_dc<true>(f.data(), nf, pg, ng, bA.data(), bB.data(), N, bA.data());

                    // 4) 误差统计
                    ErrStats sF, sT, sDC;
                    for (size_t k = 0; k < n_out; ++k)
                    {
                        const int64_t exp_i64 = expected_value(pat, k, nf, ng, refF[k]);
                        const double exp_d = static_cast<double>(exp_i64);
                        sF.add(refF[k], exp_d, exp_i64);
                        sT.add(outT[k], exp_d, exp_i64);
                        sDC.add(bA[k], exp_d, exp_i64);
                    }
                    gF.merge(sF);
                    gT.merge(sT);
                    gDC.merge(sDC);

                    std::printf("2^%-3d %-9zu %-3s | %-10.2e %-10.2e %-10.2e | %-7zu %-7zu %-7zu\n",
                                log_n, n_out, sq ? "SQ" : "AB",
                                sF.max_abs(), sT.max_abs(), sDC.max_abs(),
                                sF.wrong(), sT.wrong(), sDC.wrong());
                }
            }
            std::printf("[Summary]\n");
            gF.print("Full");
            gT.print("Trunc");
            gDC.print("DC");
        }
    };

    // ==================== 测试调度器 ====================
    class TestRunner
    {
    public:
        template <typename StageT>
        void add_stage(uint64_t seed)
        {
            stages_.push_back(std::make_unique<StageT>(fft_, seed));
        }

        int run_all()
        {
            for (auto &stage : stages_)
            {
                if (!stage->run())
                    return 1;
            }
            std::printf("ALL DONE.\n");
            return 0;
        }

    private:
        FFT<double> fft_;
        std::vector<std::unique_ptr<FFTTestStage>> stages_;
    };
} // namespace tft_test

#include "bind_cpu.hpp"
int main()
{
    try
    {
        bind_cpu(0);
        tft_test::TestRunner runner;
        runner.add_stage<tft_test::ComplexConvStage>(20261215ULL);
        runner.add_stage<tft_test::RealConvStage>(20261216ULL);
        runner.add_stage<tft_test::ErrorComparisonStage>(20261217ULL);
        return runner.run_all();
    }
    catch (const std::exception &ex)
    {
        std::fprintf(stderr, "ERROR: %s\n", ex.what());
        return 1;
    }
}