# numetron's library for the otok recipe: the back end of the headers (NUMETRON_COMPILED) and, with NUMETRON_ASM,
# numetron's own x86-64 assembly (MIT), MASM with MSVC and GAS otherwise; the headers installed beside it. The same
# sources as lib/CMakeLists.txt of numetron without the GMP-derived (LGPL) routines; NUMETRON_SOURCE is the checkout.
# The same file in recipe/windows, recipe/linux, recipe/android and recipe/apple (a recipe directory holds all its
# files): keep them identical.
cmake_minimum_required(VERSION 3.20)
project(numetron LANGUAGES CXX)

option(NUMETRON_ASM "numetron's x86-64 assembly kernels" ON)
if (NOT NUMETRON_SOURCE)
    message(FATAL_ERROR "NUMETRON_SOURCE: the numetron checkout")
endif()
set(S ${NUMETRON_SOURCE})

set(sources ${S}/src/backend.cpp ${S}/src/umul_large.cpp ${S}/src/udiv_large.cpp)
set(asm_names add_sub_n karatsuba_interp karatsuba_mul mul_basecase_adx sqr_basecase_adx)
if (NUMETRON_ASM)
    if (MSVC)
        enable_language(ASM_MASM)
        foreach(name ${asm_names})
            list(APPEND sources ${S}/src/arch/x86_64/${name}.asm)
        endforeach()
    else()
        enable_language(ASM)
        foreach(name ${asm_names})
            list(APPEND sources ${S}/src/arch/x86_64/${name}.s)
        endforeach()
    endif()
endif()

add_library(numetron STATIC ${sources})
target_include_directories(numetron PRIVATE ${S}/include)
target_compile_definitions(numetron PRIVATE NUMETRON_BUILDING_LIBRARY NUMETRON_COMPILED)
if (NUMETRON_ASM)
    target_compile_definitions(numetron PRIVATE NUMETRON_BACKEND_ASM)
else()
    target_compile_definitions(numetron PRIVATE NUMETRON_NO_ASM)
endif()
target_compile_features(numetron PRIVATE cxx_std_23)

install(TARGETS numetron ARCHIVE DESTINATION lib)
install(DIRECTORY ${S}/include/numetron DESTINATION include)
