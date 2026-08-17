cmake_minimum_required(VERSION 3.18)

project(mepgl LANGUAGES CXX CUDA)

include(GNUInstallDirs)
include(CTest)

if(POLICY CMP0167)
  cmake_policy(SET CMP0167 NEW)
endif()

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
find_package(Boost REQUIRED COMPONENTS json program_options)

set(MEPGL_SOLVER_SOURCES
  mepgl.cu
  convergence.cu
  convergence_report.cpp
  convergence_tracker.cpp
  options.cpp
  nlcg.cu
  interpolation.cu
  parallel_sum.cu
  io.cu
  cnpy.cpp
)

# Precision is the only remaining build-time physics axis: every configuration
# produces both a single- (mepgl-solver-f32) and a double-precision
# (mepgl-solver-f64) executable, so the launcher can select the one matching a
# simulation. Component count and thin-film/magnetic-self-field selection are
# runtime choices inside each executable, made via --multicomponent/--thin-film.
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
  target_link_libraries(
    ${target_name}
    PRIVATE stdc++fs ZLIB::ZLIB Boost::json Boost::program_options cusparse
  )
  target_compile_options(${target_name} PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
  )
  target_compile_definitions(${target_name} PRIVATE ${ARGN})

  install(
    TARGETS ${target_name}
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  )
endfunction()

mepgl_add_solver_variant(f32)
mepgl_add_solver_variant(f64 MEPGL_DOUBLE_PRECISION DOUBLE_PRECISION)

if(BUILD_TESTING)
  add_executable(
    mepgl_convergence_tracker_test
    tests/convergence_tracker.cpp
    convergence_report.cpp
    convergence_tracker.cpp
  )
  target_include_directories(
    mepgl_convergence_tracker_test
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_link_libraries(mepgl_convergence_tracker_test PRIVATE Boost::json)
  target_compile_options(mepgl_convergence_tracker_test PRIVATE -UNDEBUG)
  add_test(NAME convergence_tracker COMMAND mepgl_convergence_tracker_test)

  add_executable(
    mepgl_options_test
    tests/options.cpp
    options.cpp
  )
  target_include_directories(
    mepgl_options_test
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}"
      "${CMAKE_CURRENT_BINARY_DIR}/generated"
  )
  target_link_libraries(mepgl_options_test PRIVATE Boost::program_options)
  target_compile_options(mepgl_options_test PRIVATE -UNDEBUG)
  add_test(NAME options COMMAND mepgl_options_test)

  # Built at single precision to match mepgl-solver-f32, where the mesh
  # validation has the least headroom. The test writes its meshes below the
  # working directory, which loadGridGeometry resolves relative to.
  add_executable(
    mepgl_grid_geometry_test
    tests/grid_geometry.cu
    io.cu
    cnpy.cpp
  )
  target_include_directories(
    mepgl_grid_geometry_test
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}"
      ${ZLIB_INCLUDE_DIRS}
  )
  target_link_libraries(mepgl_grid_geometry_test PRIVATE stdc++fs ZLIB::ZLIB)
  target_compile_options(mepgl_grid_geometry_test PRIVATE -UNDEBUG)
  add_test(
    NAME grid_geometry
    COMMAND mepgl_grid_geometry_test
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  )
endif()
