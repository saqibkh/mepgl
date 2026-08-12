cmake_minimum_required(VERSION 3.18)

project(mepgl LANGUAGES CXX CUDA)

include(GNUInstallDirs)

if(POLICY CMP0167)
  cmake_policy(SET CMP0167 NEW)
endif()

option(MEPGL_MULTICOMPONENT "Build with the second condensate enabled" ON)
option(MEPGL_THIN_FILM "Build without magnetic self-field terms" OFF)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../pyproject.toml" MEPGL_PYPROJECT)
string(
  REGEX MATCH
  "version[ \t]*=[ \t]*\"([^\"]+)\""
  MEPGL_VERSION_MATCH
  "${MEPGL_PYPROJECT}"
)
if(NOT CMAKE_MATCH_1)
  message(FATAL_ERROR "Could not read the MEPGL version from pyproject.toml")
endif()
set(MEPGL_VERSION "${CMAKE_MATCH_1}")

if(CMAKE_CUDA_ARCHITECTURES)
  set(MEPGL_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
else()
  set(MEPGL_CUDA_ARCHITECTURES "compiler-default")
endif()
configure_file(build_config.hpp.in generated/build_config.hpp @ONLY)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(ZLIB REQUIRED)
find_package(Boost REQUIRED COMPONENTS program_options)

set(MEPGL_SOLVER_SOURCES
  mepgl.cu
  nlcg.cu
  interpolation.cu
  parallel_sum.cu
  io.cu
  cnpy.cpp
)

# Precision is not a build-time choice: every configuration produces both a
# single- (mepgl-solver-f32) and a double-precision (mepgl-solver-f64)
# executable, so the launcher can select the one matching a simulation.
function(mepgl_add_solver_variant variant_suffix)
  set(target_name "mepgl_solver_${variant_suffix}")

  add_executable(${target_name} ${MEPGL_SOLVER_SOURCES})
  set_target_properties(${target_name} PROPERTIES OUTPUT_NAME "mepgl-solver-${variant_suffix}")
  target_include_directories(
    ${target_name}
    PRIVATE
      ${ZLIB_INCLUDE_DIRS}
      "${CMAKE_CURRENT_BINARY_DIR}/generated"
  )
  target_link_libraries(${target_name} PRIVATE stdc++fs ZLIB::ZLIB Boost::program_options cusparse)
  target_compile_options(${target_name} PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
  )
  target_compile_definitions(${target_name} PRIVATE ${ARGN})
  if(MEPGL_MULTICOMPONENT)
    target_compile_definitions(${target_name} PRIVATE MULTICOMPONENT)
  endif()
  if(MEPGL_THIN_FILM)
    target_compile_definitions(${target_name} PRIVATE NO_SELF_FIELD)
  endif()

  install(
    TARGETS ${target_name}
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  )
endfunction()

mepgl_add_solver_variant(f32)
mepgl_add_solver_variant(f64 MEPGL_DOUBLE_PRECISION DOUBLE_PRECISION)
