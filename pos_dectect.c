#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "VideoStream.h"
#include "StreamIO.h"

// 攝像頭與影像處理設定
#define IMG_W 128
#define IMG_H 128
#define N (IMG_W*IMG_H)
#define CAM_FPS 30

// --- 影像緩衝 ---
static float imgA[N];
static float imgB[N];
static float fft_buffer[N*2];
static float temp_buffer[N*2];
// 專用緩衝區：用來保存參考影像 (imgA) 的 FFT，避免被 fft_2d() 的暫存運算覆蓋
static float fftA_buffer[N*2];

// 攝像頭物件（RGB）
VideoSetting config(VIDEO_D1, CAM_FPS, VIDEO_RGB, 0);
StreamIO videoStreamer(1, 1);
uint32_t img_addr = 0;

// RGB 暫存緩衝區（D1解析度）
#define CAM_BUF_SIZE (720*480*3)
static uint8_t rgb_buffer_local[CAM_BUF_SIZE];

// 複數結構
typedef struct { float real, imag; } Complex;

// 位元反轉
void bit_reverse(Complex* data, int n) {
    int j = 0;
    for (int i = 1; i < n; i++) {
        int bit = n >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j ^= bit;
        if (i < j) { Complex t = data[i]; data[i] = data[j]; data[j] = t; }
    }
}

// 一維 FFT
void simple_fft(Complex* data, int n, int inverse) {
    bit_reverse(data, n);
    for (int size = 2; size <= n; size <<= 1) {
        float ang = (inverse ? 2.0f : -2.0f) * M_PI / size;
        Complex wlen = {cosf(ang), sinf(ang)};
        for (int i = 0; i < n; i += size) {
            Complex w = {1.0f, 0.0f};
            for (int j = 0; j < size/2; j++) {
                Complex u = data[i + j];
                Complex v = {
                    data[i + j + size/2].real * w.real - data[i + j + size/2].imag * w.imag,
                    data[i + j + size/2].real * w.imag + data[i + j + size/2].imag * w.real
                };
                data[i + j] = (Complex){u.real + v.real, u.imag + v.imag};
                data[i + j + size/2] = (Complex){u.real - v.real, u.imag - v.imag};
                float w_temp = w.real * wlen.real - w.imag * wlen.imag;
                w.imag = w.real * wlen.imag + w.imag * wlen.real;
                w.real = w_temp;
            }
        }
    }
    if (inverse) for (int i = 0; i < n; i++) { data[i].real /= n; data[i].imag /= n; }
}

// 二維 FFT
void fft_2d(float* data, int width, int height, int inverse) {
    Complex* cdata = (Complex*)data;
    Complex* temp = (Complex*)temp_buffer;
    for (int y = 0; y < height; y++) simple_fft(&cdata[y * width], width, inverse);
    for (int x = 0; x < width; x++) {
        for (int y = 0; y < height; y++) temp[y] = cdata[y * width + x];
        simple_fft(temp, height, inverse);
        for (int y = 0; y < height; y++) cdata[y * width + x] = temp[y];
    }
}

// RGB888 -> 灰階縮放
void rgb_to_gray_and_resize(uint8_t* rgb_data, float* gray_output,
                            int src_w, int src_h, int dst_w, int dst_h) {
    for (int y = 0; y < dst_h; y++) {
        for (int x = 0; x < dst_w; x++) {
            int src_x = (x * src_w) / dst_w;
            int src_y = (y * src_h) / dst_h;
            int idx = (src_y * src_w + src_x) * 3;
            uint8_t r = rgb_data[idx];
            uint8_t g = rgb_data[idx + 1];
            uint8_t b = rgb_data[idx + 2];
            gray_output[y * dst_w + x] = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        }
    }
}

// 相位相關計算
void phase_correlation_optimized(float* a, float* b, int width, int height, float* shift_x, float* shift_y) {
    for (int i = 0; i < N; i++) { fft_buffer[2*i] = a[i]; fft_buffer[2*i+1] = 0.0f; }
    fft_2d(fft_buffer, width, height, 0);
    for (int i = 0; i < N*2; i++) temp_buffer[i] = fft_buffer[i];
    // 使用獨立緩衝區保存 imgA 的頻域結果，避免之後被覆寫
    for (int i = 0; i < N*2; i++) fftA_buffer[i] = fft_buffer[i];
    for (int i = 0; i < N; i++) { fft_buffer[2*i] = b[i]; fft_buffer[2*i+1] = 0.0f; }
    fft_2d(fft_buffer, width, height, 0);
    for (int i = 0; i < N; i++) {
        float a_re = fftA_buffer[2*i], a_im = fftA_buffer[2*i+1];
        float b_re = fft_buffer[2*i], b_im = fft_buffer[2*i+1];
        float re = a_re * b_re + a_im * b_im;
        float im = a_im * b_re - a_re * b_im;
        float mag = sqrtf(re*re + im*im) + 1e-9f;
        fft_buffer[2*i] = re / mag; fft_buffer[2*i+1] = im / mag;
    }
    fft_2d(fft_buffer, width, height, 1);
    float maxVal = -1.0f; int maxIdx = 0;
    for (int i = 0; i < N; i++) { if (fft_buffer[2*i] > maxVal) { maxVal = fft_buffer[2*i]; maxIdx = i; } }
    int peakX = maxIdx % width, peakY = maxIdx / width;
    if (peakX > width/2) peakX -= width;
    if (peakY > height/2) peakY -= height;
    *shift_x = -(float)peakX; *shift_y = -(float)peakY;
}

// 初始化攝像頭
bool init_camera() {
    Serial.println("初始化 AMB82 攝像頭...");
    Camera.configVideoChannel(0, config);
    Camera.videoInit();
    Camera.channelBegin(0);
    delay(2000);
    Serial.println("攝像頭初始化完成");
    return true;
}

// 捕獲與處理
bool capture_and_process_frame(float* output) {
    Camera.getImage(0, (uint32_t*)rgb_buffer_local, &img_addr);
    rgb_to_gray_and_resize(rgb_buffer_local, output, 720, 480, IMG_W, IMG_H);

    // 打印前 6 個灰階值
    // Serial.printf("gray[0..5] = %.1f %.1f %.1f %.1f %.1f %.1f\n",
    //               output[0], output[1], output[2], output[3], output[4], output[5]);
    Serial.print("gray[0..5] = ");
    Serial.print(output[0], 1);
    Serial.print(" ");
    Serial.print(output[1], 1);
    Serial.print(" ");
    Serial.print(output[2], 1);
    Serial.print(" ");
    Serial.print(output[3], 1);
    Serial.print(" ");
    Serial.print(output[4], 1);
    Serial.print(" ");
    Serial.print(output[5], 1);
    Serial.print("\n");

    return true;
}

// 即時位移檢測
void detect_motion() {
    static bool first_frame = true;
    static unsigned long last_detection = 0;
    static float total_x = 0.0f, total_y = 0.0f;
    static int detection_count = 0;
    unsigned long current_time = millis();

    if (current_time - last_detection >= 200) {
        last_detection = current_time;
        if (!capture_and_process_frame(imgB)) return;

        if (first_frame) {
            memcpy(imgA, imgB, sizeof(imgA));
            first_frame = false;
            Serial.println("已捕獲參考幀");
            return;
        }

        float dx, dy;
        unsigned long start_time = millis();
        phase_correlation_optimized(imgA, imgB, IMG_W, IMG_H, &dx, &dy);
        unsigned long process_time = millis() - start_time;

        total_x += dx; total_y += dy; detection_count++;

        // Serial.printf("幀 #%d | 位移: (%.2f, %.2f) | 處理時間: %lums", detection_count, dx, dy, process_time);
        Serial.print("幀 #");
        Serial.print(detection_count);
        Serial.print(" | 位移: (");
        Serial.print(dx, 2);
        Serial.print(", ");
        Serial.print(dy, 2);
        Serial.print(") | 處理時間: ");
        Serial.print(process_time);
        Serial.print("ms");

        if (fabs(dx) > 0.5f || fabs(dy) > 0.5f) {
            Serial.print(" | ");
            if (dx > 0.5f) Serial.print("右移 ");
            else if (dx < -0.5f) Serial.print("左移 ");
            if (dy > 0.5f) Serial.print("下移 ");
            else if (dy < -0.5f) Serial.print("上移 ");
        } else Serial.print(" | 靜止");
        Serial.println();

        if (detection_count % 20 == 0) {
            Serial.println("\n=== 20幀統計 ===");
            // Serial.printf("平均位移: (%.2f, %.2f)\n", total_x / detection_count, total_y / detection_count);
            Serial.print("平均位移: (");
            Serial.print(total_x / detection_count, 2);
            Serial.print(", ");
            Serial.print(total_y / detection_count, 2);
            Serial.print(")\n");

            // Serial.printf("總累積位移: (%.1f, %.1f)\n", total_x, total_y);
            Serial.print("總累積位移: (");
            Serial.print(total_x, 1);
            Serial.print(", ");
            Serial.print(total_y, 1);
            Serial.print(")\n");

            Serial.println("------------------------");
        }

        // 暫時停用 EMA 更新參考幀
        // float alpha = 0.1f; 
        // for (int i = 0; i < N; i++) imgA[i] = alpha*imgB[i] + (1.0f-alpha)*imgA[i];
    }
}

// 記憶體使用
void print_memory_usage() {
    size_t total_static = sizeof(imgA) + sizeof(imgB) + sizeof(fft_buffer) + sizeof(temp_buffer) + sizeof(fftA_buffer);
    Serial.print("靜態記憶體使用: "); Serial.print(total_static); Serial.println(" bytes");
}

// --- Arduino ---
void setup() {
    Serial.begin(115200);
    while(!Serial) delay(100);
    Serial.println("=== AMB82 RGB 即時位移檢測系統 (128x128) ===");
    print_memory_usage();
    if (!init_camera()) { Serial.println("攝像頭初始化失敗！"); while(1) delay(1000); }
    Serial.println("=== 開始即時檢測 ===");
}

void loop() {
    detect_motion();
    delay(10);
}
