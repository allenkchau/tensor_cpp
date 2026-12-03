add_executable(tensor_cpp_demo
    demo.cpp)


target_link_libraries(tensor_cpp_demo
    PRIVATE
        tensor_cpp)
