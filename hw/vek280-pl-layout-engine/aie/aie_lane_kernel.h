#pragma once
#include <adf.h>

void aie_plio_lane_pass(input_stream<int32> *__restrict in,
                        output_stream<int32> *__restrict out);
