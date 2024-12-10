#include <micro_ros_arduino.h>
#include <stdio.h>
#include <rcl/rcl.h>
#include <rcl/error_handling.h>
#include <rclc/rclc.h>
#include <rclc/executor.h>
#include <std_msgs/msg/int32.h>
#include <WiFi.h>

const char* ssid = "Quanser_UVS";
const char* password = "UVS_wifi";

// Set your static IP address
IPAddress local_IP(192, 168, 2, 100);  // Example: 192.168.8.100
IPAddress gateway(192, 168, 2, 1);     // Typically your router IP
IPAddress subnet(255, 255, 255, 0);    // Common subnet mask

rcl_subscription_t subscriber;
std_msgs__msg__Int32 msg;
rclc_executor_t executor;
rclc_support_t support;
rcl_allocator_t allocator;
rcl_node_t node;

#define LED_PIN 13
#define OUTPUTPIN  22

#define RCCHECK(fn) { rcl_ret_t temp_rc = fn; if((temp_rc != RCL_RET_OK)){error_loop();}}
#define RCSOFTCHECK(fn) { rcl_ret_t temp_rc = fn; if((temp_rc != RCL_RET_OK)){}}

void error_loop() {
  while (1) {
    digitalWrite(LED_PIN, !digitalRead(LED_PIN));
    delay(100);
  }
}

void subscription_callback(const void * msgin) {
  const std_msgs__msg__Int32 * msg = (const std_msgs__msg__Int32 *)msgin;
  if (msg->data == 0)
  {
    digitalWrite(OUTPUTPIN, LOW);
  }
  else if (msg->data == 1)
  {
    digitalWrite(OUTPUTPIN, HIGH);
  }
  else
  {}
}

void setup() {
  Serial.begin(115200);
  
  // Set static IP configuration
  if (!WiFi.config(local_IP, gateway, subnet)) {
    Serial.println("Static IP Configuration failed.");
    return;
  }

  WiFi.begin(ssid, password);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.println("Connecting to WiFi...");
  }
  
  Serial.println("Connected to WiFi.");
  Serial.print("IP Address: ");
  Serial.println(WiFi.localIP());
  
  delay(2000);
  Serial.println("Starting CU node...");

  set_microros_wifi_transports("Quanser_UVS", "UVS_wifi", "192.168.2.250", 8888);
  
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, HIGH);

  pinMode(OUTPUTPIN, OUTPUT);
  digitalWrite(OUTPUTPIN, LOW);

  delay(500); // Delay to allow WiFi to connect

  allocator = rcl_get_default_allocator();

  // Create init_options
  if (rclc_support_init(&support, 0, NULL, &allocator) != RCL_RET_OK) {
    Serial.println("Failed to initialize support");
    error_loop();
  }

  // Create node
  if (rclc_node_init_default(&node, "cu_node", "", &support) != RCL_RET_OK) {
    Serial.println("Failed to initialize node");
    error_loop();
  }

  // Create subscriber
  if (rclc_subscription_init_default(
        &subscriber,
        &node,
        ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Int32),
        "cu_cmd") != RCL_RET_OK) {
    Serial.println("Failed to initialize subscriber");
    error_loop();
  }

  // Create executor
  if (rclc_executor_init(&executor, &support.context, 1, &allocator) != RCL_RET_OK) {
    Serial.println("Failed to initialize executor");
    error_loop();
  }

  if (rclc_executor_add_subscription(&executor, &subscriber, &msg, &subscription_callback, ON_NEW_DATA) != RCL_RET_OK) {
    Serial.println("Failed to add subscription to executor");
    error_loop();
  }

  Serial.println("Node and executor initialized successfully.");
}

void loop() {
  //RCCHECK(rclc_executor_spin_some(&executor, RCL_MS_TO_NS(100)));

  rclc_executor_spin(&executor);
}
