// arduinohand.ino
// PCから "親指,人差し指,中指,薬指,小指[,手首]" を受け取って、ハンドを動かす
// 指:   0 = 握る, 180 = 開く
// 手首: 0〜180（6つ目は省略可。省略したら手首は今の位置のまま）
//   手首は起動時には電源を入れない（勝手に動かない）。最初の6値の行で初めて動き出す。
//   手首は1回の指令で飛ばず、WRIST_STEP_MS ごとに1度ずつ目標へ近づく。
// 数字はちょうど5個か6個、各 0〜180 の整数だけ受け付ける。それ以外の行は全部無視（ERR）。
// 受け取った 0〜180 は、それぞれの安全な範囲（MIN〜MAX）に変換される

#include <Servo.h>

// ===== 設定 =====
const long BAUD = 115200;
const unsigned long TIMEOUT_MS = 1000;  // これ以上データが来なければ「途切れた」と判断
const bool ECHO = true;                 // 受け取った角度をシリアルモニタに表示するか

const uint8_t FINGER_PINS[5] = {7, 6, 5, 4, 3};  // 親指, 人差し指, 中指, 薬指, 小指
const uint8_t WRIST_PIN = 2;

// 指ごとの動ける範囲（実際に測った値）
const int FINGER_MIN[5] = {30, 30, 30, 30, 30};       // 握る側の限界
const int FINGER_MAX[5] = {140, 140, 140, 140, 140};  // 開く側の限界

// 手首: 受け取った 0〜180 をそのままサーボ角にする。
// 実際の限界（手のひら側・手の甲側）は PC 側で測って守る: ./demo.sh wrist-limits
const int WRIST_MIN = 0;
const int WRIST_MAX = 180;
const unsigned long WRIST_STEP_MS = 8;   // 1度/8ms = 最大 約125度/秒
const unsigned long LINE_GAP_MS = 100;   // 行の途中でこれ以上止まったら、その行は捨てる

// ===== ここから下は基本さわらなくてOK =====
Servo fingers[5];
Servo wrist;

char buf[48];
uint8_t len = 0;
unsigned long lastReceived = 0;
unsigned long lastChar = 0;
bool timedOut = false;
bool dropping = false;         // 長すぎる行の残りを、改行まで捨てている
bool wristOn = false;          // 最初の6値の行まで手首は attach しない
int wristNow = 90, wristGoal = 90;
unsigned long lastWristStep = 0;

// 0〜180 の入力を、指定した範囲に変換
int toRange(int input, int minA, int maxA) {
  input = constrain(input, 0, 180);
  return map(input, 0, 180, minA, maxA);
}

// 親指(0)だけ向きが逆なので反転して書き込む
void writeFinger(int i, int angle) {
  fingers[i].write(i == 0 ? 180 - angle : angle);
}

// 手首も向きが逆
void writeWrist(int angle) {
  wrist.write(180 - angle);
}

// "数字,数字,..." を厳密に読む。数字が 5 か 6 個、各 0〜180、余計な文字なし。成功なら個数を返す
int parseLine(const char* line, int* a) {
  int n = 0;
  const char* p = line;
  while (true) {
    if (*p < '0' || *p > '9') return -1;
    long v = 0;
    int digits = 0;
    while (*p >= '0' && *p <= '9') {
      v = v * 10 + (*p - '0');
      if (++digits > 3) return -1;
      p++;
    }
    if (v > 180 || n >= 6) return -1;
    a[n++] = (int)v;
    if (*p == '\0') break;
    if (*p != ',') return -1;
    p++;
  }
  return (n == 5 || n == 6) ? n : -1;
}

// 1行分のデータを読んで、ハンドを動かす
void handleLine(char* line) {
  int a[6];
  int n = parseLine(line, a);
  if (n < 0) {
    if (ECHO) Serial.println("ERR bad format");  // 形がおかしいデータは無視（何も動かさない）
    return;
  }

  int angles[5];
  for (int i = 0; i < 5; i++) {
    angles[i] = toRange(a[i], FINGER_MIN[i], FINGER_MAX[i]);
    writeFinger(i, angles[i]);
  }

  int wristAngle = -1;
  if (n == 6) {
    wristAngle = toRange(a[5], WRIST_MIN, WRIST_MAX);
    wristGoal = wristAngle;
    if (!wristOn) {           // 最初の1回だけ: その位置で電源を入れる
      wristNow = wristGoal;
      writeWrist(wristNow);
      wrist.attach(WRIST_PIN);
      wristOn = true;
    }
  }

  lastReceived = millis();
  timedOut = false;

  if (ECHO) {
    Serial.print("OK servo=");
    for (int i = 0; i < 5; i++) {
      Serial.print(angles[i]);
      Serial.print(",");
    }
    if (wristAngle >= 0) {
      Serial.print(" wrist=");
      Serial.println(wristAngle);
    } else {
      Serial.println(" wrist=(unchanged)");
    }
  }
}

void setup() {
  Serial.begin(BAUD);

  // 最初は指を全部開いてから接続（急に動かないように）。手首は最初の6値の行まで触らない
  for (int i = 0; i < 5; i++) {
    writeFinger(i, FINGER_MAX[i]);
    fingers[i].attach(FINGER_PINS[i]);
  }

  lastReceived = millis();
  Serial.println("READY");
}

void loop() {
  // 届いた文字を1つずつためて、改行が来たら1行として処理
  // 行の途中で送信が止まった（PC 側が落ちた等）→ その半端な行は捨てる
  if ((len > 0 || dropping) && millis() - lastChar > LINE_GAP_MS) {
    len = 0;
    dropping = false;
  }
  while (Serial.available() > 0) {
    char c = Serial.read();
    lastChar = millis();
    if (c == '\n') {
      buf[len] = '\0';
      if (!dropping) handleLine(buf);
      dropping = false;
      len = 0;
    } else if (c != '\r') {
      if (len < sizeof(buf) - 1) {
        buf[len++] = c;
      } else {
        len = 0;  // 長すぎるデータは、次の改行まで全部捨てる
        dropping = true;
      }
    }
  }

  // 手首は目標へ少しずつ
  if (wristOn && wristNow != wristGoal && millis() - lastWristStep >= WRIST_STEP_MS) {
    wristNow += (wristGoal > wristNow) ? 1 : -1;
    writeWrist(wristNow);
    lastWristStep = millis();
  }

  // データが途切れたら、その場で止まる（新しい指示を出さないだけ）
  if (!timedOut && millis() - lastReceived > TIMEOUT_MS) {
    timedOut = true;
    if (ECHO) Serial.println("TIMEOUT (holding position)");
  }
}