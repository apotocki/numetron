-- numetron through the recipe's CMakeLists.txt (from the recipe's directory, with the checkout as NUMETRON_SOURCE):
-- libnumetron.a and the headers, without the assembly (the library's C++ kernels on every ABI). Position-independent:
-- the static library goes into the app's shared libraries.

function build(slice, options, deps)
    otok.cmake{ source = slice.recipe, defines = {
        NUMETRON_SOURCE = slice.source, NUMETRON_ASM = false, CMAKE_POSITION_INDEPENDENT_CODE = true,
    } }
    local p = slice.prefix
    return { libraries = { numetron = otok.glob("lib/libnumetron.a", p)[1] }, headers = p .. "/include" }
end
