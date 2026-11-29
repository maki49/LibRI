// Check the legacy CWCG upload layout on unequal axes and after replacing tensor values.
#include <RI/global/Tensor.h>
#include <RI/ri/gpu/GPU_Data_Input.h>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
    omp_set_num_threads(1);
    using Key = std::pair<int,std::array<int,3>>;
    using Input = RI::GPU_Data::Input<int,Key,double>;
    using Map = Input::Matrix_Map;
    const Key key{1,{0,0,0}};
    Map source;
    auto &tensor=source[2][key];
    tensor=RI::Tensor<double>({3,5,7});
    auto fill=[&](double seed) {
        for(size_t u=0;u<3;++u)
            for(size_t p=0;p<5;++p)
                for(size_t i=0;i<7;++i)
                    tensor.ptr()[(u*5+p)*7+i]=seed+100*u+10*p+i;
    };
    auto check=[&](Input& work,bool swapped) {
        work.finish_deferred_copies();
        for(size_t u=0;u<3;++u)
            for(size_t p=0;p<5;++p)
                for(size_t i=0;i<7;++i) {
                    auto offset=(swapped?p*3+u:u*5+p)*7+i;
                    if(work.host_values[offset]!=tensor.ptr()[(u*5+p)*7+i])
                        throw std::runtime_error("Incorrect staged coefficient layout");
                }
    };
    for(bool swapped: {false,true}) {
        fill(0.);
        Input cold;
        cold.transpose_first_axes_on_pack(swapped);
        const auto& block=cold.insert(2,key,tensor);
        if(block.shape[0]!=(swapped?5:3) || block.shape[1]!=(swapped?3:5) || block.shape[2]!=7)
            throw std::runtime_error("Incorrect planned shape");
        cold.insert(2,key,tensor);
        const auto layout=cold.take_layout();
        cold.bind_layout(layout);
        check(cold,swapped);
        fill(-45.25);
        Input next;
        next.transpose_first_axes_on_pack(swapped);
        next.load_layout(layout,source);
        check(next,swapped);
    }
    std::cout<<"C[u,p,i] with (u,p,i)=(3,5,7): cold and cached original/transposed layouts passed\n";
}
