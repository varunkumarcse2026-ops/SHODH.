#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <SoftwareSerial.h>

// ---------------- BLUETOOTH SETUP ----------------
// HC-05 TXD -> Pin 2, HC-05 RXD -> Pin 3 (via 1k/2k voltage divider)
SoftwareSerial btSerial(2, 3);

// ---------------- L298N MOTOR PINS ----------------
const int IN1 = 8;
const int IN2 = 9;
const int IN3 = 10;
const int IN4 = 11;
// Optional PWM speed pins (only used if ENA/ENB jumpers are removed)
const int ENA = 5;
const int ENB = 6;
int motorSpeed = 220; // 0 to 255

// ---------------- PCA9685 SERVO SETUP ----------------
Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver();

// Standard SG90 pulse range at 50 Hz (tweak slightly if a servo hums at 0 or max)
#define SERVOMIN 120  // ~0 degrees
#define SERVOMAX 520  // ~180 degrees

// PCA9685 channels (0-3 on the left side near the capacitor)
// Change to 12, 13, 14, 15 if keeping plugs on the rightmost block
const uint8_t CH_BASE  = 0;
const uint8_t CH_LOWER = 1;
const uint8_t CH_UPPER = 2;
const uint8_t CH_CLAW  = 3;

// EXACT MECHANICAL LIMITS (in degrees)
const int BASE_MIN  = 0,  BASE_MAX  = 180;
const int LOWER_MIN = 0,  LOWER_MAX = 120;
const int UPPER_MIN = 0,  UPPER_MAX = 90;
const int CLAW_MIN  = 0,  CLAW_MAX  = 45;

// Home / Starting angles
const int BASE_HOME  = 90; // Front-facing
const int LOWER_HOME = 60;
const int UPPER_HOME = 45;
const int CLAW_HOME  = 20;

// Current servo angles
int baseAngle  = BASE_HOME;
int lowerAngle = LOWER_HOME;
int upperAngle = UPPER_HOME;
int clawAngle  = CLAW_HOME;

// Step size per Bluetooth command
const int ARM_STEP  = 10;
const int CLAW_STEP = 5;

// Convert degree angle to PCA9685 12-bit PWM pulse
void setServoAngle(uint8_t channel, int angle) {
  angle = constrain(angle, 0, 180);
  int pulse = map(angle, 0, 180, SERVOMIN, SERVOMAX);
  pwm.setPWM(channel, 0, pulse);
}

void homeArm() {
  baseAngle  = BASE_HOME;
  lowerAngle = LOWER_HOME;
  upperAngle = UPPER_HOME;
  clawAngle  = CLAW_HOME;

  setServoAngle(CH_BASE,  baseAngle);
  setServoAngle(CH_LOWER, lowerAngle);
  setServoAngle(CH_UPPER, upperAngle);
  setServoAngle(CH_CLAW,  clawAngle);
}

// ---------------- MOTOR CONTROL ----------------
void stopCar() {
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, LOW);
}

void moveForward() {
  analogWrite(ENA, motorSpeed);
  analogWrite(ENB, motorSpeed);
  digitalWrite(IN1, HIGH);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, HIGH);
  digitalWrite(IN4, LOW);
}

void moveBackward() {
  analogWrite(ENA, motorSpeed);
  analogWrite(ENB, motorSpeed);
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, HIGH);
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, HIGH);
}

void turnLeft() {
  analogWrite(ENA, motorSpeed);
  analogWrite(ENB, motorSpeed);
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, HIGH);
  digitalWrite(IN3, HIGH);
  digitalWrite(IN4, LOW);
}

void turnRight() {
  analogWrite(ENA, motorSpeed);
  analogWrite(ENB, motorSpeed);
  digitalWrite(IN1, HIGH);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, HIGH);
}

// ---------------- SETUP ----------------
void setup() {
  Serial.begin(9600);
  btSerial.begin(9600);

  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  pinMode(IN3, OUTPUT);
  pinMode(IN4, OUTPUT);
  pinMode(ENA, OUTPUT);
  pinMode(ENB, OUTPUT);
  stopCar();

  pwm.begin();
  pwm.setPWMFreq(50);
  delay(10);

  homeArm();
  Serial.println("4WD Car + 4DOF Arm Ready!");
}

// ---------------- MAIN LOOP ----------------
void loop() {
  if (btSerial.available()) {
    char cmd = btSerial.read();

    switch (cmd) {
      // --- 4WD CAR CONTROLS ---
      case 'F': moveForward();  break;
      case 'B': moveBackward(); break;
      case 'L': turnLeft();     break;
      case 'R': turnRight();    break;
      case 'S': stopCar();      break;

      // --- 4DOF ARM CONTROLS ---
      case '1': // Base Left (+)
        baseAngle = constrain(baseAngle + ARM_STEP, BASE_MIN, BASE_MAX);
        setServoAngle(CH_BASE, baseAngle);
        Serial.print("Base: "); Serial.println(baseAngle);
        break;

      case '2': // Base Right (-)
        baseAngle = constrain(baseAngle - ARM_STEP, BASE_MIN, BASE_MAX);
        setServoAngle(CH_BASE, baseAngle);
        Serial.print("Base: "); Serial.println(baseAngle);
        break;

      case '3': // Lower Arm (+)
        lowerAngle = constrain(lowerAngle + ARM_STEP, LOWER_MIN, LOWER_MAX);
        setServoAngle(CH_LOWER, lowerAngle);
        Serial.print("Lower: "); Serial.println(lowerAngle);
        break;

      case '4': // Lower Arm (-)
        lowerAngle = constrain(lowerAngle - ARM_STEP, LOWER_MIN, LOWER_MAX);
        setServoAngle(CH_LOWER, lowerAngle);
        Serial.print("Lower: "); Serial.println(lowerAngle);
        break;

      case '5': // Upper Arm (+)
        upperAngle = constrain(upperAngle + ARM_STEP, UPPER_MIN, UPPER_MAX);
        setServoAngle(CH_UPPER, upperAngle);
        Serial.print("Upper: "); Serial.println(upperAngle);
        break;

      case '6': // Upper Arm (-)
        upperAngle = constrain(upperAngle - ARM_STEP, UPPER_MIN, UPPER_MAX);
        setServoAngle(CH_UPPER, upperAngle);
        Serial.print("Upper: "); Serial.println(upperAngle);
        break;

      case '7': // Claw Open/Move (+)
        clawAngle = constrain(clawAngle + CLAW_STEP, CLAW_MIN, CLAW_MAX);
        setServoAngle(CH_CLAW, clawAngle);
        Serial.print("Claw: "); Serial.println(clawAngle);
        break;

      case '8': // Claw Close/Move (-)
        clawAngle = constrain(clawAngle - CLAW_STEP, CLAW_MIN, CLAW_MAX);
        setServoAngle(CH_CLAW, clawAngle);
        Serial.print("Claw: "); Serial.println(clawAngle);
        break;

      case 'H': // Return all joints to Home
        homeArm();
        Serial.println("Arm Homed");
        break;
    }
  }
}