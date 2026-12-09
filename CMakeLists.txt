cmake_minimum_required(VERSION 3.21)
project(stem_stats VERSION 1.1.0 LANGUAGES CXX)

option(STEM_STATS_NO_EXCEPTIONS_RTTI "Compile stem_stats without C++ exceptions and RTTI" OFF)
option(STEM_STATS_WARNINGS_AS_ERRORS "Treat compiler warnings as errors in stem_stats" ${PROJECT_IS_TOP_LEVEL})
option(STEM_STATS_BUILD_TESTS "Build stem_stats unit tests and header purity checks" ${PROJECT_IS_TOP_LEVEL})

if(NOT TARGET keel::keel)
    find_package(keel QUIET CONFIG)
endif()
if(NOT TARGET keel::keel)
    include(FetchContent)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../keel" CACHE PATH "Local keel checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel" CACHE PATH "Local keel checkout")
    endif()
    if(STEM_STATS_NO_EXCEPTIONS_RTTI)
        set(KEEL_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel
        GIT_REPOSITORY https://github.com/keelcpp/keel.git
        GIT_TAG        02202e9f389157740048dea77bf31900fdf70337
    )
    FetchContent_MakeAvailable(keel)
endif()

if(NOT TARGET stem::specfun)
    find_package(stem_specfun QUIET CONFIG)
    if(TARGET stem::stem_specfun AND NOT TARGET stem::specfun)
        add_library(stem::specfun ALIAS stem::stem_specfun)
    endif()
endif()
if(NOT TARGET stem::specfun)
    include(FetchContent)
    set(STEM_SPECFUN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(STEM_STATS_NO_EXCEPTIONS_RTTI)
        set(STEM_SPECFUN_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../specfun/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_SPECFUN)
        set(FETCHCONTENT_SOURCE_DIR_STEM_SPECFUN "${CMAKE_CURRENT_SOURCE_DIR}/../specfun" CACHE PATH "Local stem_specfun checkout")
    endif()
    FetchContent_Declare(
        stem_specfun
        GIT_REPOSITORY https://github.com/stemcpp/specfun.git
        GIT_TAG        040a9614b19f1e3fee93116cfdb28abd47659ae8
    )
    FetchContent_MakeAvailable(stem_specfun)
endif()

if(NOT TARGET keel::linalg)
    find_package(keel_linalg QUIET CONFIG)
    if(TARGET keel::keel_linalg AND NOT TARGET keel::linalg)
        add_library(keel::linalg ALIAS keel::keel_linalg)
    endif()
endif()
if(NOT TARGET keel::linalg)
    include(FetchContent)
    set(KEEL_LINALG_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(STEM_STATS_NO_EXCEPTIONS_RTTI)
        set(KEEL_LINALG_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../linalg/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_LINALG)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_LINALG "${CMAKE_CURRENT_SOURCE_DIR}/../linalg" CACHE PATH "Local keel_linalg checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/linalg/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_LINALG)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_LINALG "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/linalg" CACHE PATH "Local keel_linalg checkout")
    endif()
    FetchContent_Declare(
        keel_linalg
        GIT_REPOSITORY https://github.com/keelcpp/linalg.git
        GIT_TAG        3efcd0d11357f642ede5a282632ee63bf18aee5d
    )
    FetchContent_MakeAvailable(keel_linalg)
endif()

if(NOT TARGET keel::random)
    find_package(keel_random QUIET CONFIG)
    if(TARGET keel::keel_random AND NOT TARGET keel::random)
        add_library(keel::random ALIAS keel::keel_random)
    endif()
endif()
if(NOT TARGET keel::random)
    include(FetchContent)
    set(KEEL_RANDOM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(STEM_STATS_NO_EXCEPTIONS_RTTI)
        set(KEEL_RANDOM_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../random/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_RANDOM)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_RANDOM "${CMAKE_CURRENT_SOURCE_DIR}/../random" CACHE PATH "Local keel_random checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/random/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_RANDOM)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_RANDOM "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/random" CACHE PATH "Local keel_random checkout")
    endif()
    FetchContent_Declare(
        keel_random
        GIT_REPOSITORY https://github.com/keelcpp/random.git
        GIT_TAG        448a3e2f3541c48a29d8059bc4c35c9943e5b71c
    )
    FetchContent_MakeAvailable(keel_random)
endif()

add_library(stem_stats STATIC
    src/distributions.cpp
    src/distributions_extra.cpp
    src/descriptive.cpp
    src/distance.cpp
    src/linkage.cpp
    src/lasso.cpp
    src/anova.cpp
    src/regress.cpp
    src/pca_lda.cpp
    src/cluster_extra.cpp
    src/ad_dw.cpp
    src/copulas.cpp
    src/mvdist.cpp
    src/hypothesis.cpp
    src/dist_fits.cpp
    src/fit_extra.cpp
    src/robust_canon.cpp
    src/stats_extra.cpp
    src/density_detrend_outlier.cpp
    src/moving_spline.cpp
    src/resample_lhs_mv.cpp
    src/adf_regress_desc.cpp
    src/stats_drivers.cpp
    src/histogram.cpp
    src/group_accum.cpp
    src/setops.cpp
)
add_library(stem::stats ALIAS stem_stats)

target_link_libraries(stem_stats
    PUBLIC keel::keel
    PRIVATE stem::specfun keel::linalg keel::random
)

target_compile_features(stem_stats PUBLIC cxx_std_20)
set_target_properties(stem_stats PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(stem_stats PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(MSVC)
    if(STEM_STATS_NO_EXCEPTIONS_RTTI)
        string(REGEX REPLACE "/EH[a-z]+" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        string(REGEX REPLACE "/GR" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        target_compile_options(stem_stats PUBLIC /EHs-c- /GR-)
        target_compile_definitions(stem_stats PUBLIC _HAS_EXCEPTIONS=0)
    endif()
else()
    if(STEM_STATS_NO_EXCEPTIONS_RTTI)
        target_compile_options(stem_stats PUBLIC -fno-exceptions -fno-rtti)
    endif()
endif()

if(STEM_STATS_BUILD_TESTS)
    enable_testing()
endif()

keel_enforce_guidelines(stem_stats
    SCOPE ALL
    BAN_STL ON
    BAN_RAW_INTS ALL
    BAN_RAW_FLOATS ALL
    BAN_ARITHMETIC_STATIC_CAST ALL
    ALLOW_STDEXCEPT OFF
    ALLOWED_ANGLE_PREFIXES "keel/" "stem/"
    HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
    SCAN_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src"
    STANDALONE_HEADERS ${STEM_STATS_BUILD_TESTS}
    TEST_NAME test_guidelines_headers
    WARNINGS ON
    WARNINGS_AS_ERRORS ${STEM_STATS_WARNINGS_AS_ERRORS}
)

include(CMakePackageConfigHelpers)
install(TARGETS stem_stats EXPORT stem_statsTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/stem DESTINATION include)
install(EXPORT stem_statsTargets
    FILE stem_statsTargets.cmake
    NAMESPACE stem::
    DESTINATION lib/cmake/stem_stats
)
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/stem_statsConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/stem_statsConfig.cmake"
    INSTALL_DESTINATION lib/cmake/stem_stats
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/stem_statsConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/stem_statsConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/stem_statsConfigVersion.cmake"
    DESTINATION lib/cmake/stem_stats
)

if(STEM_STATS_BUILD_TESTS)
    add_executable(test_stats tests/test_stats.cpp)
    target_link_libraries(test_stats PRIVATE stem::stats)
    keel_enforce_guidelines(test_stats
        SCOPE ALL
        BAN_STL ON
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        BAN_ARITHMETIC_STATIC_CAST ALL
        ALLOW_STDEXCEPT OFF
        ALLOWED_ANGLE_PREFIXES "keel/" "stem/"
        WARNINGS ON
        WARNINGS_AS_ERRORS ${STEM_STATS_WARNINGS_AS_ERRORS}
    )
    add_test(NAME test_stats COMMAND test_stats)

    set(KEEL_DEP_INC_CLEAN "")
    foreach(DEP_TGT keel::keel)
        get_target_property(DEP_INC_DIRS ${DEP_TGT} INTERFACE_INCLUDE_DIRECTORIES)
        foreach(IDIR IN LISTS DEP_INC_DIRS)
            string(REGEX REPLACE "\\$<BUILD_INTERFACE:([^>]+)>" "\\1" IDIR_STRIPPED "${IDIR}")
            if(NOT IDIR_STRIPPED MATCHES "\\$<INSTALL_INTERFACE:" AND EXISTS "${IDIR_STRIPPED}")
                list(APPEND KEEL_DEP_INC_CLEAN "${IDIR_STRIPPED}")
            endif()
        endforeach()
    endforeach()
    list(REMOVE_DUPLICATES KEEL_DEP_INC_CLEAN)
    string(REPLACE ";" "|" KEEL_DEP_INC_JOINED "${KEEL_DEP_INC_CLEAN}")
    string(REPLACE ";" "|" KEEL_STD_INC_JOINED "${CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES}")

    add_test(
        NAME test_header_purity
        COMMAND ${CMAKE_COMMAND}
            "-DKEEL_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-DKEEL_DEP_INC_DIRS=${KEEL_DEP_INC_JOINED}"
            "-DCOMPILER_PATH=${CMAKE_CXX_COMPILER}"
            "-DCOMPILER_ID=${CMAKE_CXX_COMPILER_ID}"
            "-DSTD_INC_DIRS=${KEEL_STD_INC_JOINED}"
            "-DCMAKE_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckHeaderPurity.cmake"
    )
endif()
