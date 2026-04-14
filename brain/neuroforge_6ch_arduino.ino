/*
 * ============================================================
 *  NeuroForge — 6-Channel EEG Firmware
 *  Arduino UNO + BioAmp EXG Pill (x6)
 * ============================================================
 *
 *  WIRING:
 *    BioAmp CH1 OUT  → A0  (Fz  — frontal midline)
 *    BioAmp CH2 OUT  → A1  (Cz  — central midline)
 *    BioAmp CH3 OUT  → A2  (Pz  — parietal midline)
 *    BioAmp CH4 OUT  → A3  (O1  — visual cortex LEFT)
 *    BioAmp CH5 OUT  → A4  (O2  — visual cortex RIGHT)
 *    BioAmp CH6 OUT  → A5  (REF — left earlobe)
 *    BioAmp VCC      → 5V
 *    BioAmp GND      → GND
 *
 *  OUTPUT FORMAT (USB Serial, 115200 baud):
 *    timestamp_us,ch1,ch2,ch3,ch4,ch5,ch6\n
 *    e.g.:  1234567,512,498,531,489,502,515
 *
 *  SAMPLE RATE: 256 Hz  (INTERVAL_US = 3906 µs)
 *
 *  HOW TO USE:
 *    1. Open Arduino IDE
 *    2. File → Open → select this file
 *    3. Tools → Board → Arduino UNO
 *    4. Tools → Port → select your COM port
 *    5. Sketch → Upload
 *    6. Open Serial Monitor (115200 baud) to verify data
 *
 *  PYTHON READS IT WITH:
 *    python eeg_extractor.py
 * ============================================================
 */

// ── Pin definitions ──────────────────────────────────────────
const int CH1_PIN = A0;   // Fz  — frontal midline
const int CH2_PIN = A1;   // Cz  — central midline
const int CH3_PIN = A2;   // Pz  — parietal midline
const int CH4_PIN = A3;   // O1  — occipital LEFT  (visual cortex)
const int CH5_PIN = A4;   // O2  — occipital RIGHT (visual cortex)
const int CH6_PIN = A5;   // REF — reference (earlobe)

// ── Sampling config ──────────────────────────────────────────
const long   SAMPLE_RATE_HZ = 256;
const long   INTERVAL_US    = 1000000L / SAMPLE_RATE_HZ;  // 3906 µs

// ── LED feedback ─────────────────────────────────────────────
const int LED_PIN = 13;   // Built-in LED: blinks every 256 samples (1 Hz)

// ── Runtime state ────────────────────────────────────────────
unsigned long lastSampleTime = 0;
unsigned long sampleCount    = 0;
bool          ledState        = false;

// ── ADC quality: oversample x4 for noise reduction ──────────
//    Reads each channel 4 times and averages.
//    Adds ~60 µs per channel but cuts noise significantly.
#define OVERSAMPLE 4

int readChannel(int pin) {
  long sum = 0;
  for (int i = 0; i < OVERSAMPLE; i++) {
    sum += analogRead(pin);
  }
  return (int)(sum / OVERSAMPLE);
}

// ────────────────────────────────────────────────────────────
void setup() {
  // Start serial at 115200 — fast enough for 6ch x 256 Hz
  Serial.begin(115200);

  // Set ADC reference to default (5V) for BioAmp EXG Pill
  analogReference(DEFAULT);

  // Small warm-up delay — lets serial + ADC stabilize
  delay(500);

  // Configure LED
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  // Send handshake — Python waits for this before reading data
  Serial.println("NEUROFORGE_START");
  Serial.print("# CHANNELS:6 RATE:");
  Serial.print(SAMPLE_RATE_HZ);
  Serial.println(" PINS:A0,A1,A2,A3,A4,A5");
  Serial.println("# FORMAT: timestamp_us,ch1,ch2,ch3,ch4,ch5,ch6");

  // Record start time
  lastSampleTime = micros();
}

// ────────────────────────────────────────────────────────────
void loop() {
  unsigned long now = micros();

  // Strict timing: only sample when interval has elapsed
  if (now - lastSampleTime >= (unsigned long)INTERVAL_US) {
    lastSampleTime += INTERVAL_US;   // Drift-corrected (not now+INTERVAL)

    // Read all 6 channels
    int ch1 = readChannel(CH1_PIN);
    int ch2 = readChannel(CH2_PIN);
    int ch3 = readChannel(CH3_PIN);
    int ch4 = readChannel(CH4_PIN);
    int ch5 = readChannel(CH5_PIN);
    int ch6 = readChannel(CH6_PIN);

    // Send CSV line: timestamp_us,ch1,ch2,ch3,ch4,ch5,ch6
    Serial.print(now);
    Serial.print(',');
    Serial.print(ch1);
    Serial.print(',');
    Serial.print(ch2);
    Serial.print(',');
    Serial.print(ch3);
    Serial.print(',');
    Serial.print(ch4);
    Serial.print(',');
    Serial.print(ch5);
    Serial.print(',');
    Serial.println(ch6);

    // LED heartbeat: toggle every 256 samples = 1 Hz blink
    sampleCount++;
    if (sampleCount % SAMPLE_RATE_HZ == 0) {
      ledState = !ledState;
      digitalWrite(LED_PIN, ledState ? HIGH : LOW);
    }
  }

  // No delay() — tight loop for accurate timing
}
