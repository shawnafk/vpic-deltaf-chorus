# Loaded in VPIC's project scope so our deck wrappers use precisely the
# dimensions, Kokkos layout, include directories and flags of the library.
set(gen "${CMAKE_BINARY_DIR}/generated-df")
if(ENABLE_KOKKOS_CUDA)
  if(NOT Kokkos_ENABLE_CUDA)
    message(FATAL_ERROR "CUDA backend not available in Kokkos")
  endif()
  find_package(CUDAToolkit REQUIRED)
else()
  if(NOT Kokkos_ENABLE_OPENMP OR NOT OpenMP_CXX_FOUND)
    message(FATAL_ERROR "CPU build needs a working OpenMP C++ compiler")
  endif()
  find_path(FFTW_INCLUDE_DIR fftw3.h HINTS "$ENV{FFTW_ROOT}/include" REQUIRED)
  find_library(FFTW_LIBRARY NAMES fftw3 HINTS "$ENV{FFTW_ROOT}/lib" REQUIRED)
endif()

# Don't allow a stock pusher/field loop from libvpic.a to mask a missing
# definition in one of our specialized objects.
get_target_property(files vpic SOURCES)
list(FILTER files EXCLUDE REGEX "/(vpic/advance|species_advance/standard/(advance_p|uncenter_p)|field_advance/standard/remote)\\.cc$")
set_property(TARGET vpic PROPERTY SOURCES "${files}")

function(deltaf_program target deck mover step)
  add_executable(${target} "${CMAKE_SOURCE_DIR}/deck/main.cc" "${CMAKE_SOURCE_DIR}/deck/wrapper.cc"
    "${gen}/${mover}.cc" "${gen}/${step}.cc" "${gen}/local_halo.cc" "${gen}/uncenter_nr.cc")
  target_compile_definitions(${target} PRIVATE INPUT_DECK="${deck}")
  target_include_directories(${target} PRIVATE "${DELTAF_ROOT}/src" "${DELTAF_ROOT}/oneway"
    "${CMAKE_SOURCE_DIR}/src/species_advance/standard"
    "${CMAKE_SOURCE_DIR}/src/field_advance/standard"
    "${CMAKE_SOURCE_DIR}/src/vpic")
  target_link_libraries(${target} PRIVATE vpic Kokkos::kokkos MPI::MPI_CXX)
  if(NOT ENABLE_KOKKOS_CUDA)
    target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
  endif()
  set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${DELTAF_BIN}")
endfunction()
deltaf_program(vpic-df deltaf.cxx local_push local_step)
deltaf_program(vpic-chorus chorus.cxx open_push step_ow)
if(ENABLE_KOKKOS_CUDA)
  target_link_libraries(vpic-chorus PRIVATE CUDA::cufft)
else()
  target_include_directories(vpic-chorus PRIVATE "${FFTW_INCLUDE_DIR}")
  target_link_libraries(vpic-chorus PRIVATE "${FFTW_LIBRARY}")
endif()
