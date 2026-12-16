-- numetron through the recipe's CMakeLists.txt (from the recipe's directory, with the checkout as NUMETRON_SOURCE):
-- the static library and the headers. The assembly is x86-64 only: on another architecture (windows-arm64) the
-- library is built without it whatever the option says. The product still passes NUMETRON_BACKEND_ASM there when
-- the option is on (a product's `when` cannot test the architecture), which is harmless: the headers call the
-- assembly kernels only on x86-64 (NUMETRON_ASM_KERNELS in config/implementation.hpp).

function build(slice, options, deps)
    local asm = options.asm and slice.arch == "x86_64"
    otok.cmake{ source = slice.recipe, defines = { NUMETRON_SOURCE = slice.source, NUMETRON_ASM = asm } }
    local p = slice.prefix
    return { libraries = { numetron = otok.glob("lib/numetron.lib", p)[1] }, headers = p .. "/include" }
end
