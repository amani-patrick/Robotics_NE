/*
 * servo_test.ino — Simple servo rotation test (no WiFi / MQTT)
 *
 * NodeMCU-32S wiring (READ THIS — most "no movement" issues are power):
 *
 *   Servo wire colors (typical):
 *     ORANGE or YELLOW = SIGNAL  -> D13 (GPIO 13)  [only this on D13]
 *     RED              = POWER   -> EXTERNAL 5V (+)  [NOT 3V3, NOT enough from USB alone]
 *     BROWN or BLACK   = GND     -> GND on ESP32
 *
 *   WRONG (what many people try):
 *     Red + Black + Signal all on VIN/GND/D13 row — VIN is board POWER INPUT,
 *     not a strong motor supply. USB cannot drive a servo reliably.
 *
 *   RIGHT (minimum test setup):
 *
 *     [USB 5V power module or 4xAA pack] ----+---- RED (servo)
 *                                            |
 *     ESP32 GND -----------------------------+---- BLACK (servo)
 *     ESP32 D13 ----------------------------- ORANGE (servo)
 *
 *   D13 vs D15: pin SIDE on the board does not matter — use jumper wires.
 *   Keep signal on D13 (GPIO 13). Avoid D15 (GPIO 15) — boot strap pin.
 *   If D13 fails, change SERVO_PIN below to 18 or 19 and move signal wire only.
 *
 * Upload, Serial Monitor 115200, press EN/RESET.
 */

#include <ESP32Servo.h>

// Signal wire only — change to 18 or 19 if you suspect a bad D13 solder pad
const int SERVO_PIN = 13;

const int ANGLE_MIN = 0;
const int ANGLE_MAX = 180;
const int ANGLE_HOME = 90;
const int STEP_DEG = 2;
const int STEP_DELAY_MS = 30;

Servo servo;
int angle = ANGLE_HOME;
int direction = 1;
bool servoReady = false;

void logLine(const char* msg) {
  Serial.println(msg);
  Serial.flush();
}

void pulseTest() {
  logLine("Pulse test: 1000us -> 2000us -> 1500us (watch/hear servo)");
  int pulses[] = {1000, 2000, 1500, 1000, 2000, 1500};
  for (int us : pulses) {
    Serial.printf("  writeMicroseconds(%d)\n", us);
    servo.writeMicroseconds(us);
    delay(1200);
  }
}

void setupServo() {
  logLine("Allocating PWM timers ...");
  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);

  Serial.printf("Attaching servo SIGNAL on GPIO %d (D%d on silkscreen) ...\n",
                SERVO_PIN, SERVO_PIN);
  servo.setPeriodHertz(50);
  servo.attach(SERVO_PIN, 500, 2400);

  logLine("Center (90 deg) ...");
  servo.write(ANGLE_HOME);
  angle = ANGLE_HOME;
  servoReady = true;
  delay(800);

  pulseTest();
  logLine("Starting continuous sweep 0 -> 180 -> 0 ...");
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println();
  logLine("=== SERVO ROTATION TEST ===");
  logLine("Serial OK. If motor never twitches during pulse test:");
  logLine("  -> RED must go to EXTERNAL 5V (1A+), not 3V3/VIN from ESP32 USB");
  logLine("  -> BLACK to GND, ORANGE to D13 only");
  logLine("  -> Share GND: ESP32 GND + power supply GND + servo GND");

  setupServo();
}

void loop() {
  if (!servoReady) return;

  angle += direction * STEP_DEG;

  if (angle >= ANGLE_MAX) {
    angle = ANGLE_MAX;
    direction = -1;
    logLine("-> MAX 180, reversing");
  } else if (angle <= ANGLE_MIN) {
    angle = ANGLE_MIN;
    direction = 1;
    logLine("-> MIN 0, reversing");
  }

  servo.write(angle);

  static int tick = 0;
  if (++tick % 12 == 0) {
    Serial.printf("angle=%3d\n", angle);
  }

  delay(STEP_DELAY_MS);
}
