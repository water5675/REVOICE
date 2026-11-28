cmake_minimum_required(VERSION 3.22)
project(REVOICE VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(REVOICE_BUILD_PLUGIN "Build the REVOICE VST3 plugin" ON)
option(REVOICE_BUILD_CLI    "Build the revoice_cli offline test harness" ON)
set(REVOICE_JUCE_DIR "" CACHE PATH "Use a local JUCE checkout instead of FetchContent")
set(REVOICE_ORT_INCLUDE_DIR "" CACHE PATH "Directory containing onnxruntime_cxx_api.h (headers only; the DLL is loaded at runtime)")

# ---------------------------------------------------------------- JUCE
if(REVOICE_JUCE_DIR)
    add_subdirectory(${REVOICE_JUCE_DIR} ${CMAKE_BINARY_DIR}/JUCE EXCLUDE_FROM_ALL)
else()
    include(FetchContent)
    FetchContent_Declare(JUCE
        GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
        GIT_TAG        8.0.15
        GIT_SHALLOW    TRUE)
    FetchContent_MakeAvailable(JUCE)
endif()

# ---------------------------------------------------------------- ONNX Runtime (headers only)
set(REVOICE_HAS_ORT 0)
if(REVOICE_ORT_INCLUDE_DIR AND EXISTS "${REVOICE_ORT_INCLUDE_DIR}/onnxruntime_cxx_api.h")
    set(REVOICE_HAS_ORT 1)
    message(STATUS "REVOICE: ONNX Runtime headers found in ${REVOICE_ORT_INCLUDE_DIR}")
else()
    message(WARNING "REVOICE: ONNX Runtime headers not found - neural stages will report 'not available' at runtime.")
endif()

set(REVOICE_CORE_SOURCES
    src/dsp/Resampler.cpp
    src/dsp/Stft.cpp
    src/dsp/Declipper.cpp
    src/dsp/SpectralVocalProcessor.cpp
    src/dsp/PitchTracker.cpp
    src/dsp/VoiceAnalysis.cpp
    src/dsp/MicProfiles.cpp
    src/dsp/Loudness.cpp
    src/dsp/Leveler.cpp
    src/dsp/ReferenceProfile.cpp
    src/ai/OrtRuntime.cpp
    src/ai/ModelManager.cpp
    src/ai/DeepFilterStream.cpp
    src/ai/RevoiceModel.cpp
    src/engine/VocalChain.cpp
    src/engine/RoundTrip.cpp
    src/engine/LiveEngine.cpp
    src/engine/OfflineRenderer.cpp
    src/engine/DeepRestoreClient.cpp
)

function(revoice_configure_target tgt)
    target_sources(${tgt} PRIVATE ${REVOICE_CORE_SOURCES})
    target_include_directories(${tgt} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(${tgt} PRIVATE
        REVOICE_HAS_ORT=${REVOICE_HAS_ORT}
        REVOICE_VERSION_STRING="${PROJECT_VERSION}"
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_USE_MP3AUDIOFORMAT=1
        JUCE_USE_FLAC=1
        JUCE_USE_OGGVORBIS=1
        JUCE_DISPLAY_SPLASH_SCREEN=0)
    if(REVOICE_HAS_ORT)
        target_include_directories(${tgt} PRIVATE ${REVOICE_ORT_INCLUDE_DIR})
    endif()
    if(MSVC)
        target_compile_options(${tgt} PRIVATE /W3 /permissive- /Zc:__cplusplus /bigobj)
    else()
        target_compile_options(${tgt} PRIVATE -Wall -Wno-unused-parameter)
        if(UNIX AND NOT APPLE)
            target_link_libraries(${tgt} PRIVATE dl pthread)
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------- Plugin
if(REVOICE_BUILD_PLUGIN)
    juce_add_plugin(REVOICE
        COMPANY_NAME "REVOICE Audio"
        BUNDLE_ID "com.revoice.revoice"
        PLUGIN_MANUFACTURER_CODE Rvce
        PLUGIN_CODE Rvc1
        PRODUCT_NAME "REVOICE"
        FORMATS VST3
        IS_SYNTH FALSE
        NEEDS_MIDI_INPUT FALSE
        NEEDS_MIDI_OUTPUT FALSE
        IS_MIDI_EFFECT FALSE
        EDITOR_WANTS_KEYBOARD_FOCUS FALSE
        VST3_CATEGORIES Fx Restoration
        COPY_PLUGIN_AFTER_BUILD FALSE)

    target_sources(REVOICE PRIVATE
        src/plugin/PluginProcessor.cpp
        src/plugin/PluginEditor.cpp
        src/plugin/Parameters.cpp
        src/plugin/Presets.cpp)
    revoice_configure_target(REVOICE)
    # brand-new VST3-only plugin: no VST2 parameter-ID compatibility needed
    target_compile_definitions(REVOICE PUBLIC JUCE_VST3_CAN_REPLACE_VST2=0)
    target_link_libraries(REVOICE PRIVATE
        juce::juce_audio_utils juce::juce_dsp juce::juce_cryptography
        juce::juce_recommended_config_flags juce::juce_recommended_lto_flags juce::juce_recommended_warning_flags)
endif()

# ---------------------------------------------------------------- CLI harness
if(REVOICE_BUILD_CLI)
    juce_add_console_app(revoice_cli PRODUCT_NAME "revoice_cli")
    target_sources(revoice_cli PRIVATE cli/revoice_cli.cpp)
    revoice_configure_target(revoice_cli)
    target_link_libraries(revoice_cli PRIVATE
        juce::juce_audio_formats juce::juce_dsp juce::juce_cryptography
        juce::juce_recommended_config_flags)
endif()
