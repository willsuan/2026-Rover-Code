// Optional, disconnected interoperability test with the team's v2 worktree.
// The sink only records normalized values. No driver, serial or ROS dependency.
#include "lease_v3.hpp"
#include "rover/command_client.hpp"
#include "rover/controller.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Bytes = std::vector<std::uint8_t>;

void require(bool test, const char* what) {
    if (!test) throw std::runtime_error(what);
}

struct Bench {
    std::deque<Bytes> writes;
    rover::CommandClient client;
    rover::StreamDecoder stream;
    rover::RoverController sink;
    std::size_t packets{0};
    std::size_t drive_bytes{0};

    Bench() : client([this](const Bytes& b) { writes.push_back(b); },
                     []() { return Bytes{}; }) {}

    void deliver(double now, std::size_t size) {
        while (!writes.empty()) {
            const auto bytes = writes.front();
            writes.pop_front();
            for (std::size_t i = 0; i < bytes.size(); i += size) {
                const auto parsed = stream.push(bytes.data() + i, std::min(size, bytes.size() - i));
                for (const auto& packet : parsed) {
                    require(sink.handle_packet(packet, now), "v2 receiver");
                    if (std::holds_alternative<rover::DriveCmd>(packet.msg)) drive_bytes += bytes.size();
                    ++packets;
                }
            }
        }
    }
};

void trace(std::size_t split) {
    Bench b;
    b.client.set_mode(rover::Mode::Teleop);
    b.deliver(0.010, split);
    b.client.drive(0.50F, -0.25F);
    b.deliver(0.040, split);
    const auto active = b.sink.update(0.050);
    require(active.enabled && active.linear == 0.50F && active.angular == -0.25F &&
            active.led == rover::LedState::Blue, "normalized output");
    require(b.drive_bytes == 17, "drive size");
    const auto status = rover::encode(b.sink.make_telemetry(33, 12.4F));
    require(status.size() == 23, "telemetry size");
    int count = 0;
    for (std::size_t i = 0; i < status.size(); i += split)
        count += b.client.receive(status.data() + i, std::min(split, status.size() - i), 0.060);
    require(count == 1 && b.client.telemetry() && b.client.telemetry()->linear == 0.50F,
            "feedback");
    b.client.heartbeat();
    b.deliver(0.175, split);
    require(!b.sink.update(0.191).enabled, "heartbeat must not refresh intent");
    b.client.drive(0.5F, 0.0F);
    b.deliver(0.201, split);
    require(!b.sink.update(0.210).enabled, "mode must be reselected");
    b.client.set_mode(rover::Mode::Autonomous);
    b.deliver(0.220, split);
    b.sink.set_autonomy_command(0.45F, 0.0F, 0.230);
    require(b.sink.update(0.231).enabled, "new autonomous grant");
    b.client.estop();
    b.deliver(0.240, split);
    b.client.release_estop();
    b.deliver(0.250, split);
    require(!b.sink.update(0.251).enabled, "release must not restore autonomy");
    require(b.packets == b.client.stats().packets_sent, "serial accounting");
}

bool source_age_gap() {
    // Simulate a benign transport backlog before any messages reach the receiver.
    Bench b;
    b.client.set_mode(rover::Mode::Teleop);
    b.client.drive(0.4F, 0.0F);
    b.deliver(0.300, 3);
    return b.sink.update(0.305).enabled;
}
}  // namespace

int main() {
    for (std::size_t size = 1; size <= 64; ++size) trace(size);
    const bool gap = source_age_gap();
    const lease_v3::Contract grant{7, 2, 4, 1, 0, 1000, 0, 1, 0, 1000};
    const lease_v3::Frame frame{lease_v3::Kind::drive, 7, 2, 4, 2, 40, 150, 300, 0, 1};
    const bool fresh = grant.deadline(frame, 300, 1, 20).has_value();
    require(!fresh, "late intent");
    std::cout << std::boolalpha
        << "{\"scope\":\"disconnected-v2-v3\",\"chunk_sizes\":64,"
           "\"drive_bytes\":17,\"telemetry_bytes\":23,"
           "\"v2_receive_time_only_enabled_after_backlog\":" << gap
        << ",\"v3_generated_time_eligible_after_backlog\":" << fresh << "}\n";
}
