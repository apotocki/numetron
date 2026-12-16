-- numetron through the recipe's CMakeLists.txt (from the recipe's directory, with the checkout as NUMETRON_SOURCE):
-- the static library and the headers. The assembly is x86-64 only: the option on another architecture is an error,
-- since the product would tell the consumers it is there (NUMETRON_BACKEND_ASM).

function build(slice, options, deps)
    if options.asm and slice.arch ~= "x86_64" then
        error("numetron: the assembly kernels are x86-64 only; build " .. slice.arch .. " with asm = false")
    end
    otok.cmake{ source = slice.recipe, defines = { NUMETRON_SOURCE = slice.source, NUMETRON_ASM = options.asm } }
    local p = slice.prefix
    return { libraries = { numetron = otok.glob("lib/numetron.lib", p)[1] }, headers = p .. "/include" }
end
