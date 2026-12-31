/*
y1 = w11*x1 + w12*x2 + w13*x3 + w14*x4 + b1
y2 = w21*x1 + w22*x2 + w23*x3 + w24*x4 + b2
y3 = w31*x1 + w32*x2 + w33*x3 + w34*x4 + b3         */ 

    //  Y=  W * X + B
    // (fout ,1)= (fout , fin)*(fin ,1) + (fout,1)

#include "Linear.hpp"
#include "detail/SimdKernels.hpp"
#include <stdexcept>
// constructor
Linear::Linear(int in_features,int out_features):
in_features(in_features),       //  initialized with in
out_features(out_features),     //  initialized with out
weights({out_features,in_features}),  //  initialized with shape (out, in)
bias({out_features})    //  initialized with shape (out)
{}

std::vector<int> Linear ::output_shape(const std::vector<int>&input_shape) const {
    if(input_shape.size()!=1){
        throw std::runtime_error("Linear expects 1d input");
    }
    return {out_features};
}

std::string Linear:: name() const {
    return "linear";
}      

 Tensor& Linear:: get_weights()  {
    return weights;
}

 Tensor& Linear:: get_bias()  {
    return bias;
}

Tensor Linear:: forward(const Tensor& input){
    const auto& in_shape = input.get_shape();
    if(in_shape.size()!=1){
        throw std::runtime_error("Linear expects 1d input");
    }
    if(in_shape[0]!=in_features){
        throw std:: runtime_error("Input dim mis_match");
    }
    const auto& w_shape = weights.get_shape();
    if(w_shape.size() != 2 || w_shape[0] != out_features || w_shape[1] != in_features){
        throw std::runtime_error("Linear weights shape mismatch");
    }
    const auto& b_shape = bias.get_shape();
    if(b_shape.size() != 1 || b_shape[0] != out_features){
        throw std::runtime_error("Linear bias shape mismatch");
    }

    Tensor out({out_features});
    cortex_simd::gemv_f32(
        out_features, in_features,
        weights.raw_data().data(),
        input.raw_data().data(),
        bias.raw_data().data(),
        out.raw_data().data());
    return out;
}       
int Linear::get_in_features() const {
    return in_features;
}

int Linear::get_out_features() const {
    return out_features;
}
long long Linear :: parameter_count() const{
    return (long long)in_features*out_features+ out_features;
}
