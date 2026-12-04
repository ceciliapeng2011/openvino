// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <openvino/runtime/tensor.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cerrno>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;

namespace minimax_h3_sample {

namespace fs = std::filesystem;

inline int run_subprocess(const std::vector<std::string>& argv, std::string* captured_stdout, bool silence_stderr) {
    if (argv.empty()) {
        return -1;
    }
    std::vector<char*> c_argv;
    c_argv.reserve(argv.size() + 1);
    for (const auto& arg : argv) {
        c_argv.push_back(const_cast<char*>(arg.c_str()));
    }
    c_argv.push_back(nullptr);

    int pipe_fds[2] = {-1, -1};
    if (captured_stdout != nullptr) {
        if (::pipe2(pipe_fds, O_CLOEXEC) != 0) {
            return -1;
        }
    }

    posix_spawn_file_actions_t actions;
    if (::posix_spawn_file_actions_init(&actions) != 0) {
        if (captured_stdout != nullptr) {
            ::close(pipe_fds[0]);
            ::close(pipe_fds[1]);
        }
        return -1;
    }
    ::posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    if (captured_stdout != nullptr) {
        ::posix_spawn_file_actions_adddup2(&actions, pipe_fds[1], STDOUT_FILENO);
    }
    if (silence_stderr) {
        ::posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    }

    pid_t pid = -1;
    const int spawn_rc = ::posix_spawnp(&pid, c_argv[0], &actions, nullptr, c_argv.data(), environ);
    ::posix_spawn_file_actions_destroy(&actions);
    if (captured_stdout != nullptr) {
        ::close(pipe_fds[1]);
    }
    if (spawn_rc != 0) {
        if (captured_stdout != nullptr) {
            ::close(pipe_fds[0]);
        }
        return -1;
    }

    if (captured_stdout != nullptr) {
        char buf[65536];
        while (true) {
            const ssize_t n = ::read(pipe_fds[0], buf, sizeof(buf));
            if (n > 0) {
                captured_stdout->append(buf, static_cast<size_t>(n));
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
        ::close(pipe_fds[0]);
    }

    int status = 0;
    pid_t rc = 0;
    while ((rc = ::waitpid(pid, &status, 0)) < 0 && errno == EINTR) {
    }
    return (rc > 0 && WIFEXITED(status)) ? WEXITSTATUS(status) : -1;
}

inline ov::Tensor parse_ppm_p6_bytes(const std::string& bytes, const std::string& label) {
    size_t pos = 0;
    const size_t n = bytes.size();
    auto next_token = [&]() -> std::string {
        while (pos < n) {
            if (bytes[pos] == '#') {
                while (pos < n && bytes[pos] != '\n') {
                    ++pos;
                }
            } else if (std::isspace(static_cast<unsigned char>(bytes[pos]))) {
                ++pos;
            } else {
                break;
            }
        }
        const size_t start = pos;
        while (pos < n && !std::isspace(static_cast<unsigned char>(bytes[pos])) && bytes[pos] != '#') {
            ++pos;
        }
        return bytes.substr(start, pos - start);
    };

    const std::string magic = next_token();
    const std::string w_str = next_token();
    const std::string h_str = next_token();
    const std::string maxv_str = next_token();
    if (magic != "P6" || w_str.empty() || h_str.empty() || maxv_str != "255") {
        throw std::runtime_error("Invalid P6 PPM header when loading image: " + label);
    }
    if (pos >= n || !std::isspace(static_cast<unsigned char>(bytes[pos]))) {
        throw std::runtime_error("Malformed P6 PPM header delimiter in: " + label);
    }
    ++pos;  // single whitespace byte after maxval

    const size_t width = static_cast<size_t>(std::stoull(w_str));
    const size_t height = static_cast<size_t>(std::stoull(h_str));
    const size_t expected_rgb_bytes = width * height * 3;
    if (pos + expected_rgb_bytes > n) {
        throw std::runtime_error("Truncated P6 PPM payload in: " + label);
    }

    ov::Tensor tensor(ov::element::u8, ov::Shape{1, height, width, 3});
    std::memcpy(tensor.data(), bytes.data() + pos, expected_rgb_bytes);
    return tensor;
}

// Loads any image into a (1, H, W, 3) u8 RGB tensor. Reads binary PPM (P6) directly;
// decodes PNG/JPEG/WebP/etc. via `ffmpeg -pix_fmt rgb24 -f image2pipe -c:v ppm -`
// (verified bit-exact with stb_image desired_channels=3, including RGBA PNGs).
inline ov::Tensor load_image_rgb_u8(const fs::path& image_path, const std::string& ffmpeg_exe = "ffmpeg") {
    if (!fs::exists(image_path)) {
        throw std::runtime_error("Image file does not exist: " + image_path.string());
    }
    {
        std::ifstream in(image_path, std::ios::binary);
        char magic[2] = {0, 0};
        if (in && in.read(magic, 2) && magic[0] == 'P' && magic[1] == '6') {
            in.seekg(0, std::ios::beg);
            std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            return parse_ppm_p6_bytes(raw, image_path.string());
        }
    }

    std::string ppm_stdout;
    const std::vector<std::string> args = {ffmpeg_exe,
                                           "-hide_banner",
                                           "-v",
                                           "error",
                                           "-i",
                                           "file:" + image_path.string(),
                                           "-frames:v",
                                           "1",
                                           "-pix_fmt",
                                           "rgb24",
                                           "-f",
                                           "image2pipe",
                                           "-c:v",
                                           "ppm",
                                           "-"};
    const int rc = run_subprocess(args, &ppm_stdout, false);
    if (rc != 0 || ppm_stdout.empty()) {
        throw std::runtime_error("Failed to decode image via '" + ffmpeg_exe + "': " + image_path.string());
    }
    return parse_ppm_p6_bytes(ppm_stdout, image_path.string());
}

// Generates a deterministic synthetic RGB gradient image of shape (1, H, W, 3) u8
// when testing without an external image file (--synthetic-image WxH).
inline ov::Tensor make_synthetic_image_rgb_u8(size_t width, size_t height) {
    ov::Tensor tensor(ov::element::u8, ov::Shape{1, height, width, 3});
    uint8_t* dst = tensor.data<uint8_t>();
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            const size_t idx = (y * width + x) * 3;
            dst[idx + 0] = static_cast<uint8_t>((x * 255) / std::max<size_t>(1, width - 1));
            dst[idx + 1] = static_cast<uint8_t>((y * 255) / std::max<size_t>(1, height - 1));
            dst[idx + 2] = static_cast<uint8_t>(((x + y) * 127) / std::max<size_t>(1, width + height - 2));
        }
    }
    return tensor;
}

inline void write_video_frames_ppm(const fs::path& artifact_dir, const std::string& stem, const ov::Tensor& frames) {
    const auto shape = frames.get_shape();
    if (shape.size() != 4 || shape[3] != 3) {
        throw std::runtime_error("write_video_frames_ppm expects shape (frames, height, width, 3)");
    }
    const size_t num_frames = shape[0];
    const size_t height = shape[1];
    const size_t width = shape[2];
    const float* src = frames.data<const float>();
    std::vector<uint8_t> row_buf(height * width * 3);
    for (size_t f = 0; f < num_frames; ++f) {
        const fs::path path = artifact_dir / (stem + "_frame" + std::to_string(f) + ".ppm");
        std::ofstream out(path, std::ios::binary);
        if (!out) {
            throw std::runtime_error("Unable to write video frame: " + path.string());
        }
        out << "P6\n" << width << " " << height << "\n255\n";
        const float* frame_src = src + f * height * width * 3;
        for (size_t i = 0; i < height * width * 3; ++i) {
            row_buf[i] = static_cast<uint8_t>(std::round(std::clamp(frame_src[i], 0.0f, 1.0f) * 255.0f));
        }
        out.write(reinterpret_cast<const char*>(row_buf.data()), static_cast<std::streamsize>(row_buf.size()));
    }
}

inline void write_wav_from_tensor(const fs::path& path, const ov::Tensor& tensor, int sample_rate) {
    const auto shape = tensor.get_shape();
    const int16_t num_channels = static_cast<int16_t>(shape.size() > 1 ? shape[0] : 1);
    const size_t num_samples = shape.size() > 1 ? shape[1] : tensor.get_size();
    const float* src = tensor.data<const float>();
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Unable to write WAV artifact: " + path.string());
    }

    const int16_t bits_per_sample = 16;
    const int32_t byte_rate = sample_rate * num_channels * bits_per_sample / 8;
    const int16_t block_align = num_channels * bits_per_sample / 8;
    const int32_t data_size = static_cast<int32_t>(num_samples * num_channels * sizeof(int16_t));
    const int32_t file_size = 36 + data_size;
    const int16_t audio_format = 1;
    const int32_t sample_rate_i32 = sample_rate;
    const int32_t fmt_size = 16;

    out.write("RIFF", 4);
    out.write(reinterpret_cast<const char*>(&file_size), 4);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    out.write(reinterpret_cast<const char*>(&fmt_size), 4);
    out.write(reinterpret_cast<const char*>(&audio_format), 2);
    out.write(reinterpret_cast<const char*>(&num_channels), 2);
    out.write(reinterpret_cast<const char*>(&sample_rate_i32), 4);
    out.write(reinterpret_cast<const char*>(&byte_rate), 4);
    out.write(reinterpret_cast<const char*>(&block_align), 2);
    out.write(reinterpret_cast<const char*>(&bits_per_sample), 2);
    out.write("data", 4);
    out.write(reinterpret_cast<const char*>(&data_size), 4);
    for (size_t i = 0; i < num_samples; ++i) {
        for (int16_t c = 0; c < num_channels; ++c) {
            const float clamped = std::clamp(src[static_cast<size_t>(c) * num_samples + i], -1.0f, 1.0f);
            const int16_t sample = static_cast<int16_t>(clamped * 32767.0f);
            out.write(reinterpret_cast<const char*>(&sample), 2);
        }
    }
}

struct MuxOutcome {
    bool muxed = false;
    std::string video_codec;
    std::string audio_codec;
};

inline MuxOutcome try_mux_mp4_with_ffmpeg(const fs::path& frame_pattern,
                                          const fs::path& audio_wav,
                                          const fs::path& output_mp4,
                                          int fps,
                                          const std::string& ffmpeg_exe = "ffmpeg") {
    MuxOutcome outcome;
    for (const char* vcodec : {"libx264", "h264_vaapi", "mpeg4"}) {
        std::vector<std::string> args = {ffmpeg_exe, "-hide_banner", "-y", "-loglevel", "error"};
        const bool vaapi = std::string(vcodec) == "h264_vaapi";
        const bool x264 = std::string(vcodec) == "libx264";
        if (vaapi) {
            args.insert(args.end(), {"-vaapi_device", "/dev/dri/renderD128"});
        }
        args.insert(args.end(),
                    {"-framerate",
                     std::to_string(fps),
                     "-i",
                     frame_pattern.string(),
                     "-i",
                     audio_wav.string(),
                     "-c:v",
                     vcodec});
        if (vaapi) {
            args.insert(args.end(), {"-b:v", "8M", "-vf", "format=nv12,hwupload"});
        } else if (x264) {
            args.insert(args.end(), {"-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                                    "-profile:v", "main", "-movflags", "+faststart"});
        } else {
            args.insert(args.end(), {"-q:v", "2", "-pix_fmt", "yuv420p"});
        }
        args.insert(args.end(), {"-c:a", "aac", "-b:a", "128k", "-shortest", output_mp4.string()});
        if (run_subprocess(args, nullptr, true) == 0) {
            outcome.muxed = true;
            outcome.video_codec = vcodec;
            outcome.audio_codec = "aac";
            return outcome;
        }
        std::error_code ec;
        fs::remove(output_mp4, ec);
    }
    return outcome;
}

}  // namespace minimax_h3_sample
