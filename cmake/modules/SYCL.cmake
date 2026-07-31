# SYCL Module — Intel GPU backend via icpx / oneAPI
if(USE_SYCL)
  # icpx must be the C++ compiler for SYCL compilation.
  # When USE_SYCL is ON, the project-wide CMAKE_CXX_COMPILER should be icpx.
else(USE_SYCL)
  return()
endif()

################################################################################################
# Config SYCL compilation and append SYCL libraries to linker_libs
# Usage:
#  dgl_config_sycl(linker_libs)
macro(dgl_config_sycl linker_libs)
  add_definitions(-DDGL_USE_SYCL)

  # icpx SYCL flags
  set(SYCL_CXX_FLAGS "-fsycl -std=c++17 -O3")
  # AOT target for BMG-G31 (B70)
  set(SYCL_AOT_FLAGS "-fsycl-targets=spir64_gen" "-Xs" "-device bmg-g31")

  # Merge into CMAKE_CXX_FLAGS for icpx
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${SYCL_CXX_FLAGS} ${SYCL_AOT_FLAGS}")

  message(STATUS "SYCL flags: ${SYCL_CXX_FLAGS} ${SYCL_AOT_FLAGS}")

  # oneMKL / oneDNN / SYCL runtime — linked implicitly by icpx -fsycl
  # No extra link libraries needed for basic SYCL

  # oneMKL for sparse blas operations (mapped from cuSPARSE)
  # Uncomment when using oneapi::mkl::sparse:
  # find_package(MKL CONFIG REQUIRED)
  # list(APPEND ${linker_libs} MKL::MKL_SYCL::BLAS)

  message(STATUS "SYCL backend configured for BMG-G31 (B70)")
endmacro()