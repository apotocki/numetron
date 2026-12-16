-- numetron through the recipe's CMakeLists.txt (from the recipe's directory, with the checkout as NUMETRON_SOURCE):
-- libnumetron.a and the headers. The GAS assembly on x86_64 when the option asm is on; arm64 has none and builds the
-- library's C++ kernels whatever the option says. Position-independent: the static library goes into shared libraries
-- too.

function build(slice, options, deps)
    local asm = options.asm and slice.arch == "x86_64"
    otok.cmake{ source = slice.recipe, defines = {
        NUMETRON_SOURCE = slice.source, NUMETRON_ASM = asm, CMAKE_POSITION_INDEPENDENT_CODE = true,
    } }
    local p = slice.prefix
    return { libraries = { numetron = otok.glob("lib/libnumetron.a", p)[1] }, headers = p .. "/include" }
end
