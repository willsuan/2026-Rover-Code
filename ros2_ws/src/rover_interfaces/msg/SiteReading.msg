# Benign read-only instrumentation. One calibrated scalar per source observation.
std_msgs/Header header
string run_id
uint64 clock_epoch
string site_id
string sample_id
string instrument_id
string calibration_id
string observation_id
string raw_artifact_key
string quantity
string unit
float64 value
float64 standard_uncertainty
bool valid
string[] flags
