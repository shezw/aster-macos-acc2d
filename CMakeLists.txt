# aster-macos-acc2d
# CMakeLists.txt | 2026-12-05
# @link    : https://shezw.com
# @author  : shezw
# @email   : hello@shezw.com

cmake_minimum_required(VERSION 3.20)
project(aster_macos_acc2d VERSION 0.1.0 LANGUAGES C CXX OBJCXX)

if(NOT APPLE)
  message(FATAL_ERROR "aster-macos-acc2d requires macOS (Apple Metal + IOSurface)")
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

option(ASTER_MACOS_ACC2D_BUILD_TESTS "Build Metal vs CPU pixel verification tests" ON)
option(ASTER_MACOS_ACC2D_APPLE_SILICON_FAST "Enable experimental Apple Silicon UMA sync fast path" OFF)

set(ASTER_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../Aster" CACHE PATH "Path to Aster repository")
set(ASTER_INCLUDE_DIR "" CACHE PATH "Direct path to Aster public include directory")

if(NOT ASTER_INCLUDE_DIR)
  if(EXISTS "${ASTER_ROOT}/include/aster/acc2d.h")
    set(ASTER_INCLUDE_DIR "${ASTER_ROOT}/include")
  else()
    message(FATAL_ERROR "Cannot locate aster/acc2d.h. Set -DASTER_ROOT=... or -DASTER_INCLUDE_DIR=...")
  endif()
endif()

# Embed shaders.metal as a C raw string literal so runtime compilation has zero file-path dependencies.
set(METAL_SHADER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders.metal")
set(METAL_SHADER_EMBED_HDR "${CMAKE_CURRENT_BINARY_DIR}/generated/metal_shaders_embed.h")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")

add_custom_command(
  OUTPUT "${METAL_SHADER_EMBED_HDR}"
  COMMAND ${CMAKE_COMMAND}
    -DINPUT_FILE=${METAL_SHADER_SRC}
    -DOUTPUT_FILE=${METAL_SHADER_EMBED_HDR}
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_metal.cmake"
  DEPENDS "${METAL_SHADER_SRC}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_metal.cmake"
  COMMENT "Embedding Metal shaders into metal_shaders_embed.h"
  VERBATIM
)

add_library(aster_macos_acc2d STATIC
  src/metal_acc2d.mm
  "${METAL_SHADER_EMBED_HDR}"
)

target_include_directories(aster_macos_acc2d
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${ASTER_INCLUDE_DIR}"
  PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
)

target_compile_definitions(aster_macos_acc2d PRIVATE
  ASTER_MACOS_ACC2D_APPLE_SILICON_FAST=$<BOOL:${ASTER_MACOS_ACC2D_APPLE_SILICON_FAST}>
)

target_compile_options(aster_macos_acc2d PRIVATE
  -fobjc-arc
  -Wall
  -Wextra
  -Wno-unused-parameter
)

target_link_libraries(aster_macos_acc2d PUBLIC
  "-framework Metal"
  "-framework IOSurface"
  "-framework QuartzCore"
  "-framework CoreFoundation"
  "-framework Foundation"
)

if(ASTER_MACOS_ACC2D_BUILD_TESTS)
  enable_testing()
  add_executable(aster_macos_acc2d_test tests/metal_acc2d_test.c)
  target_link_libraries(aster_macos_acc2d_test PRIVATE aster_macos_acc2d m)
  target_compile_options(aster_macos_acc2d_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME aster_macos_acc2d_pixel_suite COMMAND aster_macos_acc2d_test)
endif()
