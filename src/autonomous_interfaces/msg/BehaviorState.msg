std_msgs/Header header

uint8 STATE_INITIALIZING = 0
uint8 STATE_LANE_FOLLOWING = 1
uint8 STATE_VEHICLE_FOLLOWING = 2
uint8 STATE_APPROACHING_INTERSECTION = 3
uint8 STATE_STOPPING_FOR_RED_LIGHT = 4
uint8 STATE_PEDESTRIAN_YIELDING = 5
uint8 STATE_OBSTACLE_AVOIDANCE = 6
uint8 STATE_LANE_CHANGING = 7
uint8 STATE_EMERGENCY_BRAKING = 8
uint8 STATE_RECOVERY = 9

uint8 state
string state_name
float32 target_speed_mps
float32 stop_distance_m
int8 lane_change_direction
string reason
