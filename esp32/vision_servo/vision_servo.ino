/*
 * BENAX Single-Speaker Camera Tracker — ESP32 firmware
 *
 * Hardware:
 *   - ESP32 (NodeMCU-32S or similar)
 *   - Servo signal → D13 (GPIO 13)
 *   - Servo VIN + GND from external 5V supply (do NOT power servo from ESP32 3.3V)
 *
 * MQTT topic: vision/benax/movement  (JSON: {"status":"MOVED_LEFT", ...})
 *
 * Commands: MOVED_LEFT, MOVED_RIGHT, CENTERED, STOPPED, OUT_OF_FRAME, SCAN
 */

#include <WiFi.h>
#include <PubSubClient.h>
#include <ESP32Servo.h>

// -------- Wi-Fi --------
const char* WIFI_SSID     = "ok";
const char* WIFI_PASSWORD = "aine@2008";

// -------- MQTT (PC LAN IP on the same Wi-Fi as ESP32) --------
const char* MQTT_SERVER   = "192.168.1.176";
const int   MQTT_PORT     = 1883;
const char* CLIENT_ID     = "esp32_benax_servo";
const char* TOPIC_MOVE    = "vision/benax/movement";
const char* TOPIC_HEART   = "vision/benax/heartbeat";

// -------- Servo on D13 (GPIO 13) --------
const int SERVO_PIN = 13;
Servo servo;

const int SERVO_MIN   = 0;
const int SERVO_MAX   = 180;
const int SERVO_HOME  = 90;
const int TRACK_STEP  = 1;   // smaller steps = less overshoot when aligning
const int SWEEP_STEP  = 1;
const int SWEEP_MS    = 90;
const unsigned long FACE_TIMEOUT_MS = 15000;
const unsigned long SCAN_COOLDOWN_MS = 4000;  // match PC LOCK_FREEZE_SEC
const unsigned long WIFI_TIMEOUT_MS = 25000;

int  currentAngle = SERVO_HOME;
bool searching    = true;
bool servoReady   = false;
int  sweepDir     = SWEEP_STEP;

unsigned long lastFaceMs    = 0;
unsigned long lastHoldMs    = 0;
unsigned long lastSweepMs   = 0;
unsigned long lastHeartMs   = 0;
unsigned long lastStatusMs  = 0;

WiFiClient   wifiClient;
PubSubClient mqtt(wifiClient);

void logLine(const char* msg) {
  Serial.println(msg);
  Serial.flush();
}

void moveServo(int delta) {
  if (!servoReady) return;
  currentAngle += delta;
  if (currentAngle < SERVO_MIN) currentAngle = SERVO_MIN;
  if (currentAngle > SERVO_MAX) currentAngle = SERVO_MAX;
  servo.write(currentAngle);
}

bool msgHas(const String& msg, const char* token) {
  return msg.indexOf(token) >= 0;
}

void handleStatus(const String& msg) {
  if (msgHas(msg, "MOVED_LEFT") || msgHas(msg, "MOVE_LEFT")) {
    searching = false;
    lastFaceMs = millis();
    moveServo(-TRACK_STEP);
    Serial.println("-> MOVED_LEFT");
  } else if (msgHas(msg, "MOVED_RIGHT") || msgHas(msg, "MOVE_RIGHT")) {
    searching = false;
    lastFaceMs = millis();
    moveServo(TRACK_STEP);
    Serial.println("-> MOVED_RIGHT");
  } else if (msgHas(msg, "CENTERED")) {
    searching = false;
    lastFaceMs = millis();
    Serial.println("-> CENTERED");
  } else if (msgHas(msg, "STOPPED")) {
    searching = false;
    lastFaceMs = millis();
    lastHoldMs = millis();
    Serial.println("-> STOPPED (parked)");
  } else if (msgHas(msg, "OUT_OF_FRAME") || msgHas(msg, "NO_FACE") || msgHas(msg, "SCAN")) {
    if (millis() - lastHoldMs < SCAN_COOLDOWN_MS) {
      Serial.println("-> SCAN ignored (hold cooldown)");
      return;
    }
    searching = true;
    Serial.println("-> SCAN");
  }
}

void mqttCallback(char* topic, byte* payload, unsigned int length) {
  String msg;
  msg.reserve(length);
  for (unsigned int i = 0; i < length; i++) {
    msg += (char)payload[i];
  }
  Serial.print("MQTT: ");
  Serial.println(msg);
  handleStatus(msg);
}

bool connectWiFi() {
  Serial.printf("Connecting to WiFi '%s'", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.disconnect(true);
  delay(200);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED) {
    if (millis() - start > WIFI_TIMEOUT_MS) {
      Serial.println("\nWiFi TIMEOUT — check SSID/password or signal.");
      return false;
    }
    delay(400);
    Serial.print(".");
  }
  Serial.printf("\nWiFi OK  IP=%s\n", WiFi.localIP().toString().c_str());
  return true;
}

bool connectMQTT() {
  Serial.print("MQTT connect to ");
  Serial.print(MQTT_SERVER);
  Serial.print(":");
  Serial.print(MQTT_PORT);
  Serial.print(" ... ");
  if (mqtt.connect(CLIENT_ID)) {
    Serial.println("OK");
    mqtt.subscribe(TOPIC_MOVE);
    Serial.printf("Subscribed: %s\n", TOPIC_MOVE);
    return true;
  }
  Serial.printf("FAIL rc=%d\n", mqtt.state());
  return false;
}

void initServo() {
  logLine("Init servo on GPIO 13 ...");
  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);

  servo.setPeriodHertz(50);
  servo.attach(SERVO_PIN, 500, 2400);
  servo.write(currentAngle);
  servoReady = true;
  logLine("Servo ready (home=90). Use external 5V for servo power.");
}

void sweepSearch() {
  if (!servoReady) return;

  unsigned long now = millis();
  if (now - lastSweepMs < SWEEP_MS) return;
  lastSweepMs = now;

  currentAngle += sweepDir;
  if (currentAngle >= SERVO_MAX) {
    currentAngle = SERVO_MAX;
    sweepDir = -SWEEP_STEP;
  } else if (currentAngle <= SERVO_MIN) {
    currentAngle = SERVO_MIN;
    sweepDir = SWEEP_STEP;
  }
  servo.write(currentAngle);
}

void printStatus() {
  Serial.printf(
    "status searching=%d angle=%d wifi=%s mqtt=%s\n",
    searching ? 1 : 0,
    currentAngle,
    WiFi.status() == WL_CONNECTED ? "up" : "down",
    mqtt.connected() ? "up" : "down"
  );
  Serial.flush();
}

void setup() {
  Serial.begin(115200);
  delay(1500);  // let USB-UART bridge come up after reset/upload
  Serial.println();
  logLine("=== BENAX ESP32 boot ===");
  logLine("Serial 115200 OK — if you see this, USB link works.");

  while (!connectWiFi()) {
    logLine("Retrying WiFi in 5 seconds ...");
    delay(5000);
  }

  mqtt.setServer(MQTT_SERVER, MQTT_PORT);
  mqtt.setCallback(mqttCallback);
  while (!connectMQTT()) {
    logLine("Retrying MQTT in 3 seconds ...");
    delay(3000);
  }

  initServo();
  logLine("Setup complete. Default mode: SCAN (servo sweep).");
  printStatus();
}

void loop() {
  unsigned long now = millis();

  if (WiFi.status() != WL_CONNECTED) {
    logLine("WiFi lost — reconnecting ...");
    while (!connectWiFi()) {
      delay(5000);
    }
  }

  if (!mqtt.connected()) {
    if (!connectMQTT()) {
      delay(2000);
      return;
    }
  }
  mqtt.loop();

  if (!searching && (now - lastFaceMs > FACE_TIMEOUT_MS)) {
    logLine("Watchdog: face timeout -> SCAN");
    searching = true;
  }

  if (searching) {
    sweepSearch();
  }

  if (now - lastHeartMs > 5000) {
    lastHeartMs = now;
    mqtt.publish(TOPIC_HEART, "{\"node\":\"esp32\",\"status\":\"ONLINE\"}");
  }

  if (now - lastStatusMs > 3000) {
    lastStatusMs = now;
    printStatus();
  }
}
