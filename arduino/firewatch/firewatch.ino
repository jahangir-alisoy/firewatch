#include <avr/wdt.h>

#define LIGHT_INVERT 0

const uint8_t GREEN_PINS[5] = {2, 3, 4, 5, 6};
const uint8_t RED_PINS[5]   = {7, 8, 9, 11, 13};
const uint8_t PIN_BUZZER = 12;
const uint8_t PIN_SMOKE  = A0;
const uint8_t PIN_TEMP   = A1;
const uint8_t PIN_LIGHT  = A2;
const uint8_t PIN_BUTTON = A3;

const unsigned long WARMUP_MS    = 20000;
const unsigned long LINK_TIMEOUT = 3000;
const unsigned long MUTE_MS      = 60000;

const uint16_t TIMER1_TOP   = 2499;
const uint8_t  REPORT_TICKS = 25;
const uint8_t  LIGHT_TICKS  = 10;

const int   SMOKE_DELTA_MIN = 60;
const int   SMOKE_DELTA_MAX = 400;
const float TEMP_MIN        = 45.0;
const float TEMP_MAX        = 70.0;
const float ROR_LIMIT       = 8.0;
const int   LIGHT_DELTA_MIN = 80;
const int   LIGHT_DELTA_MAX = 500;
const uint8_t LIGHT_LEVEL_MAX = 3;

const uint8_t BUZZER_FROM = 6;
const unsigned int BEEP_EVERY_MS[5] = {1500, 1100,  800,  550,  350};
const unsigned int BEEP_LONG_MS[5]  = { 100,  140,  180,  220,  250};
const unsigned int BEEP_HZ[5]       = {2000, 2200, 2400, 2600, 2800};

volatile bool tick = false;

float smokeBase = 0, lightBase = -1;
float tempC = 0;
int   smokeRaw = 0, lightRaw = 1023;
uint8_t localLevel = 0, pcLevel = 0, shownLevel = 0;
uint8_t reportCount = 0, lightCount = 0;

unsigned long lastPcMsg = 0, muteUntil = 0;
bool linked = false, warm = true, everLinked = false;

float tempRing[7];
uint8_t ringIdx = 0, ringFill = 0;
unsigned long lastRingSample = 0;

char rxBuf[16];
uint8_t rxLen = 0;

ISR(TIMER1_COMPA_vect) {
  tick = true;
}

void startTimer1() {
  noInterrupts();
  TCCR1A = 0;
  TCCR1B = 0;
  TCNT1  = 0;
  OCR1A  = TIMER1_TOP;
  TCCR1B = _BV(WGM12) | _BV(CS11) | _BV(CS10);
  TIMSK1 = _BV(OCIE1A);
  interrupts();
}

int readAvg(uint8_t pin) {
  long sum = 0;
  for (uint8_t i = 0; i < 8; i++) sum += analogRead(pin);
  return sum / 8;
}

uint8_t scale(float v, float lo, float hi) {
  if (v < lo) return 0;
  if (v >= hi) return 10;
  return 1 + (uint8_t)((v - lo) * 9.0 / (hi - lo));
}

bool muted() { return millis() < muteUntil; }

void handleCommand(const char *cmd) {
  if (cmd[0] == 'L') {
    int v = atoi(cmd + 1);
    pcLevel = constrain(v, 0, 10);
    lastPcMsg = millis();
    everLinked = true;
  } else if (cmd[0] == 'M') {
    muteUntil = millis() + MUTE_MS;
  }
}

void readSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (rxLen) { rxBuf[rxLen] = 0; handleCommand(rxBuf); rxLen = 0; }
    } else if (rxLen < sizeof(rxBuf) - 1) {
      rxBuf[rxLen++] = c;
    }
  }
}

void readButton() {
  static bool last = HIGH;
  static unsigned long changedAt = 0;
  bool now = digitalRead(PIN_BUTTON);
  if (now != last && millis() - changedAt > 40) {
    changedAt = millis();
    last = now;
    if (now == LOW) muteUntil = muted() ? 0 : millis() + MUTE_MS;
  }
}

void readSensors() {
  smokeRaw = readAvg(PIN_SMOKE);
  float t = readAvg(PIN_TEMP) * 500.0 / 1023.0;
  tempC = (tempC == 0) ? t : tempC * 0.8 + t * 0.2;
  lightRaw = readAvg(PIN_LIGHT);
#if LIGHT_INVERT
  lightRaw = 1023 - lightRaw;
#endif

  if (warm) {
    smokeBase = (smokeBase == 0) ? smokeRaw : smokeBase * 0.95 + smokeRaw * 0.05;
    if (millis() > WARMUP_MS) warm = false;
  } else if (smokeRaw - smokeBase < SMOKE_DELTA_MIN / 2) {
    smokeBase += (smokeRaw - smokeBase) * 0.003;
  }

  if (++lightCount >= LIGHT_TICKS) {
    lightCount = 0;
    float bright = 1023 - lightRaw;
    if (lightBase < 0) lightBase = bright;
    float d = bright - lightBase;
    lightBase += d * ((warm || d < LIGHT_DELTA_MIN / 2) ? 0.05 : 0.002);
  }

  if (millis() - lastRingSample >= 10000 || ringFill == 0) {
    lastRingSample = millis();
    tempRing[ringIdx] = tempC;
    ringIdx = (ringIdx + 1) % 7;
    if (ringFill < 7) ringFill++;
  }
}

uint8_t computeLocal() {
  if (warm) return 0;

  uint8_t smokeL = scale(smokeRaw - smokeBase, SMOKE_DELTA_MIN, SMOKE_DELTA_MAX);
  uint8_t tempL  = scale(tempC, TEMP_MIN, TEMP_MAX);
  if (ringFill == 7) {
    float rise = tempC - tempRing[ringIdx];
    if (rise >= ROR_LIMIT && tempL < 6) tempL = 6;
  }
  uint8_t lightL = scale((1023 - lightRaw) - lightBase, LIGHT_DELTA_MIN, LIGHT_DELTA_MAX);
  if (lightL > LIGHT_LEVEL_MAX) lightL = LIGHT_LEVEL_MAX;

  uint8_t lvl = max(smokeL, max(tempL, lightL));
  uint8_t agreeing = (smokeL >= 3) + (tempL >= 3) + (lightL >= 3);
  if (agreeing >= 2) lvl = min(10, lvl + 2);
  return lvl;
}

void drawLeds() {
  if (warm && shownLevel == 0) {
    uint8_t pos = (millis() / 120) % 10;
    for (uint8_t i = 0; i < 5; i++) {
      digitalWrite(GREEN_PINS[i], i == pos);
      digitalWrite(RED_PINS[i], i + 5 == pos);
    }
    return;
  }
  for (uint8_t i = 0; i < 5; i++) {
    digitalWrite(GREEN_PINS[i], shownLevel <= i + 1);
    digitalWrite(RED_PINS[i],   shownLevel >= i + 6);
  }
}

void driveBuzzer() {
  static unsigned int playing = 0;
  unsigned int hz = 0;
  if (!muted() && shownLevel >= BUZZER_FROM) {
    uint8_t k = shownLevel - BUZZER_FROM;
    if (millis() % BEEP_EVERY_MS[k] < BEEP_LONG_MS[k]) hz = BEEP_HZ[k];
  }
  if (hz != playing) {
    playing = hz;
    if (hz) tone(PIN_BUZZER, hz);
    else    noTone(PIN_BUZZER);
  }
}

void report() {
  Serial.print("D,");
  Serial.print(smokeRaw);              Serial.print(',');
  Serial.print((int)smokeBase);        Serial.print(',');
  Serial.print((int)(tempC * 10));     Serial.print(',');
  Serial.print(lightRaw);              Serial.print(',');
  Serial.print(localLevel);            Serial.print(',');
  Serial.print(shownLevel);            Serial.print(',');
  Serial.print(muted() ? 1 : 0);       Serial.print(',');
  Serial.println(warm ? 1 : 0);
}

void controlCycle() {
  readSensors();

  linked = everLinked && (millis() - lastPcMsg < LINK_TIMEOUT);
  localLevel = computeLocal();
  shownLevel = linked ? max(pcLevel, localLevel) : localLevel;

  drawLeds();
  driveBuzzer();

  if (++reportCount >= REPORT_TICKS) {
    reportCount = 0;
    report();
  }

  wdt_reset();
}

void setup() {
  MCUSR = 0;
  wdt_disable();

  Serial.begin(115200);
  for (uint8_t i = 0; i < 5; i++) {
    pinMode(GREEN_PINS[i], OUTPUT);
    pinMode(RED_PINS[i], OUTPUT);
  }
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_BUTTON, INPUT_PULLUP);

  startTimer1();
  wdt_enable(WDTO_2S);
}

void loop() {
  readSerial();
  readButton();

  if (tick) {
    tick = false;
    controlCycle();
  }
}
