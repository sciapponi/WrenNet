idf_component_register(
    SRCS "main.cpp"
         "wrennet_preprocessing.cpp"
    INCLUDE_DIRS "."
    REQUIRES esp-dl
             esp-dsp
             esp_driver_i2s
)

target_compile_options(${COMPONENT_LIB} PRIVATE
    -O3
    -ffast-math
    -funroll-loops
)

target_add_binary_data(${COMPONENT_LIB} "model/wrennet.espdl" BINARY)
target_add_binary_data(${COMPONENT_LIB} "test_blackbird.pcm" BINARY)
