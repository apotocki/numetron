// Numetron — Compile-time and runtime arbitrary-precision arithmetic
// (c) 2025 Alexander Pototskiy
// Licensed under the MIT License. See LICENSE file for details.

#include "test_common.hpp"

#include "numetron/float_format.hpp"
#include "numetron/integer_view.hpp"

#include <bit>
#include <limits>
#include <sstream>
#include <string_view>

namespace numetron {

void test_hex_float_string()
{
    // double
    CHECK_EQUAL(to_hex_float_string(1.0), "0x1p+0");
    CHECK_EQUAL(to_hex_float_string(3.0), "0x1.8p+1");
    CHECK_EQUAL(to_hex_float_string(-0.5), "-0x1p-1");
    CHECK_EQUAL(to_hex_float_string(0.1), "0x1.999999999999Ap-4");
    CHECK_EQUAL(to_hex_float_string(0.1, false), "0x1.999999999999ap-4");
    CHECK_EQUAL(to_hex_float_string(0.0), "0x0p+0");
    CHECK_EQUAL(to_hex_float_string(-0.0), "-0x0p+0");
    CHECK_EQUAL(to_hex_float_string(std::bit_cast<double>(uint64_t{ 1 })), "0x0.0000000000001p-1022"); // the least subnormal
    CHECK_EQUAL(to_hex_float_string(std::numeric_limits<double>::infinity()), "inf");
    CHECK_EQUAL(to_hex_float_string(-std::numeric_limits<double>::infinity()), "-inf");
    CHECK_EQUAL(to_hex_float_string(std::numeric_limits<double>::quiet_NaN()), "NaN");

    // float
    CHECK_EQUAL(to_hex_float_string(1.0f), "0x1p+0");
    CHECK_EQUAL(to_hex_float_string(0.1f), "0x1.99999Ap-4");
    CHECK_EQUAL(to_hex_float_string(std::bit_cast<float>(uint32_t{ 1 })), "0x0.000002p-126");

    // float16
    CHECK_EQUAL(to_hex_float_string(float16::from_bits(0x3C00)), "0x1p+0");
    CHECK_EQUAL(to_hex_float_string(float16::from_bits(0x7BFF)), "0x1.FFCp+15"); // max, 65504
    CHECK_EQUAL(to_hex_float_string(float16::from_bits(0x0001)), "0x0.004p-14"); // the least subnormal
    CHECK_EQUAL(to_hex_float_string(float16::from_bits(0xFC00)), "-inf");
    CHECK_EQUAL(to_hex_float_string(float16::from_bits(0x7E00)), "NaN");
}

void test_general_string()
{
    // double: plain for a decimal exponent in [-5, 15]
    CHECK_EQUAL(to_general_string(1.0), "1.0");
    CHECK_EQUAL(to_general_string(0.1), "0.1");
    CHECK_EQUAL(to_general_string(-2.5), "-2.5");
    CHECK_EQUAL(to_general_string(123.456), "123.456");
    CHECK_EQUAL(to_general_string(1500.0), "1500.0");
    CHECK_EQUAL(to_general_string(0.00015), "0.00015");
    CHECK_EQUAL(to_general_string(0.000015), "0.000015");
    CHECK_EQUAL(to_general_string(1e15), "1000000000000000.0");
    // scientific outside it
    CHECK_EQUAL(to_general_string(1e16), "1e+16");
    CHECK_EQUAL(to_general_string(1.5e20), "1.5e+20");
    CHECK_EQUAL(to_general_string(1e-7), "1e-7");
    CHECK_EQUAL(to_general_string(-1.25e-300), "-1.25e-300");
    // zeros and non-finite
    CHECK_EQUAL(to_general_string(0.0), "0.0");
    CHECK_EQUAL(to_general_string(-0.0), "-0.0");
    CHECK_EQUAL(to_general_string(std::numeric_limits<double>::infinity()), "inf");
    CHECK_EQUAL(to_general_string(std::numeric_limits<double>::quiet_NaN()), "NaN");
    // a custom range
    CHECK_EQUAL(to_general_string(1500.0, -5, 2), "1.5e+3");

    // float: its own resolution
    CHECK_EQUAL(to_general_string(0.1f), "0.1");
    CHECK_EQUAL(to_general_string(16777216.0f), "16777216.0");
    CHECK_EQUAL(to_general_string(-0.0f), "-0.0");

    // float16
    CHECK_EQUAL(to_general_string(float16::from_bits(0x3C00)), "1.0");
    CHECK_EQUAL(to_general_string(float16::from_bits(0x7BFF)), "65504.0");
    CHECK_EQUAL(to_general_string(float16::from_bits(0x7BFF), decimal_shortest_mode::native), "65500.0");
    CHECK_EQUAL(to_general_string(float16::from_bits(0x2E66)), "0.0999755859375"); // 0.1 rounded to float16
    CHECK_EQUAL(to_general_string(float16::from_bits(0x2E66), decimal_shortest_mode::native), "0.1");
    CHECK_EQUAL(to_general_string(float16::from_bits(0x8000)), "-0.0");
    CHECK_EQUAL(to_general_string(float16::from_bits(0x7C00)), "inf");
}

void test_fancy_print_min_digits()
{
    auto print = [](uint64_t v, unsigned int base, uint8_t group_sz, size_t min_digits) {
        std::ostringstream os;
        fancy_print(os, integer_view{ v }, base, group_sz, std::string_view{ " " }, base == 16, min_digits);
        return os.str();
    };
    CHECK_EQUAL(print(1, 16, 4, 8), "0x0000 0001");
    CHECK_EQUAL(print(0xDBFF0000010001ull, 16, 4, 16), "0x00db ff00 0001 0001");
    CHECK_EQUAL(print(1234567, 10, 3, 0), "1 234 567");
    CHECK_EQUAL(print(12345, 16, 4, 2), "0x3039"); // longer than min_digits: unchanged
}

void test_float_from_string()
{
    constexpr uint64_t none = ~uint64_t{ 0 };
    auto f64 = [](std::string_view t) { auto b = float_bits_from_string(t, 11, 52); return b ? *b : none; };
    auto f32 = [](std::string_view t) { auto b = float_bits_from_string(t, 8, 23); return b ? *b : none; };
    auto f16 = [](std::string_view t) { auto b = float_bits_from_string(t, 5, 10); return b ? *b : none; };
    auto d = [](double v) { return std::bit_cast<uint64_t>(v); };
    auto f = [](float v) { return static_cast<uint64_t>(std::bit_cast<uint32_t>(v)); };

    // the compiler's literals are correctly rounded: the same bits
    CHECK_EQUAL(f64("1"), d(1.0));
    CHECK_EQUAL(f64("0.1"), d(0.1));
    CHECK_EQUAL(f64("-2.5e-3"), d(-2.5e-3));
    CHECK_EQUAL(f64("1e23"), d(1e23));
    CHECK_EQUAL(f64("123456789012345678901234567890"), d(123456789012345678901234567890.0));
    CHECK_EQUAL(f64("1.7976931348623157e308"), d(1.7976931348623157e308)); // the largest
    CHECK_EQUAL(f64("2.2250738585072011e-308"), d(2.2250738585072011e-308)); // about the least normal
    CHECK_EQUAL(f64("2.2250738585072014e-308"), d(2.2250738585072014e-308));
    CHECK_EQUAL(f64("4.9e-324"), uint64_t{ 1 }); // the least subnormal
    CHECK_EQUAL(f64("2.4703282292062328e-324"), uint64_t{ 1 }); // just above its half: up
    CHECK_EQUAL(f64("2.4703282292062327e-324"), uint64_t{ 0 }); // just below: a zero
    CHECK_EQUAL(f64("1e-400"), uint64_t{ 0 });
    CHECK_EQUAL(f64("-1e-400"), d(-0.0));
    CHECK_EQUAL(f64("9007199254740993"), d(9007199254740992.0)); // 2^53 + 1: a tie, to even
    CHECK_EQUAL(f64("9007199254740995"), d(9007199254740996.0));
    CHECK_EQUAL(f32("0.1"), f(0.1f));
    CHECK_EQUAL(f32("3.4028235e38"), f(3.4028235e38f));
    CHECK_EQUAL(f32("1e-45"), uint64_t{ 1 });
    CHECK_EQUAL(f32("1.17549435e-38"), f(1.17549435e-38f));
    CHECK_EQUAL(f32("16777217"), f(16777216.0f)); // 2^24 + 1: a tie, to even
    CHECK_EQUAL(f16("1"), uint64_t{ 0x3C00 });
    CHECK_EQUAL(f16("0.1"), uint64_t{ 0x2E66 });
    CHECK_EQUAL(f16("65504"), uint64_t{ 0x7BFF }); // the largest
    CHECK_EQUAL(f16("65519"), uint64_t{ 0x7BFF });
    CHECK_EQUAL(f16("6e-8"), uint64_t{ 0x0001 }); // the least subnormal (5.96e-8)
    CHECK_EQUAL(f16("6.103515625e-5"), uint64_t{ 0x0400 }); // the least normal

    // beyond the largest finite: no value (not an infinity)
    CHECK_EQUAL(f64("1.8e308"), none);
    CHECK_EQUAL(f64("1e400"), none);
    CHECK_EQUAL(f32("3.5e38"), none);
    CHECK_EQUAL(f16("65520"), none); // a tie of 65504 and 65536: to even is up, beyond
    CHECK_EQUAL(f16("1e5"), none);

    // the forms
    CHECK_EQUAL(f64(".5"), d(0.5));
    CHECK_EQUAL(f64("5."), d(5.0));
    CHECK_EQUAL(f64("+1E+0"), d(1.0));
    CHECK_EQUAL(f64(" 1.5 "), d(1.5));
    CHECK_EQUAL(f64("-0"), d(-0.0));
    CHECK_EQUAL(f64("0e999999999"), d(0.0));
    CHECK_EQUAL(f64("1" + std::string(1000, '0') + "e-1000"), d(1.0)); // past 800 digits
    CHECK_EQUAL(f64("0." + std::string(1000, '0') + "1e1001"), d(1.0));
    for (std::string_view bad : { "", " ", ".", "-", "e5", "1e", "1e+", "1.2.3", "0x10", "1e+-2", "--1", "1 2", "inf1", "+-1" }) {
        CHECK_EQUAL(f64(bad), none);
    }

    // the non-finite ones, as to_general_string writes them (any case)
    CHECK_EQUAL(f64("inf"), d(std::numeric_limits<double>::infinity()));
    CHECK_EQUAL(f64("-inf"), d(-std::numeric_limits<double>::infinity()));
    CHECK_EQUAL(f64("Infinity"), d(std::numeric_limits<double>::infinity()));
    CHECK_EQUAL(f64("NaN"), uint64_t{ 0x7FF8000000000000 });
    CHECK_EQUAL(f64("-nan"), uint64_t{ 0xFFF8000000000000 });
    CHECK_EQUAL(f16("-inf"), uint64_t{ 0xFC00 });
    CHECK_EQUAL(f16("NaN"), uint64_t{ 0x7E00 });

    // to_general_string reads back to the same value
    for (double v : { 0.1, 1.5, -1e-7, 6.02214076e23, 5e-324, 1.7976931348623157e308, 123.456, 1e15, 1e16 }) {
        CHECK_EQUAL(f64(to_general_string(v)), d(v));
    }
    for (float v : { 0.1f, 3.4028235e38f, 1e-45f, 16777216.0f, -2.5f }) {
        CHECK_EQUAL(f32(to_general_string(v)), f(v));
    }
    for (uint16_t b : { uint16_t{ 0x3C00 }, uint16_t{ 0x2E66 }, uint16_t{ 0x7BFF }, uint16_t{ 0x0001 }, uint16_t{ 0x8400 } }) {
        CHECK_EQUAL(f16(to_general_string(float16::from_bits(b))), uint64_t{ b });
        CHECK_EQUAL(f16(to_general_string(float16::from_bits(b), decimal_shortest_mode::native)), uint64_t{ b });
    }

    CHECK(from_general_string<double>("0.25") == 0.25);
    CHECK(from_general_string<float>("0.25") == 0.25f);
    CHECK(from_general_string<float16>("0.25")->to_bits() == 0x3400);
    CHECK(!from_general_string<double>("x").has_value());
}

}
