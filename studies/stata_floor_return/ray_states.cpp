// Classify survey disks using native Hokuyo ray intersections in the laser frame.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Point { double x, y; };
struct BeamScan { double start, step; std::vector<double> ranges; };
constexpr double pi = 3.14159265358979323846;

std::vector<double> parse(const std::string& line) {
    std::vector<double> values;
    const char* cur = line.c_str();
    while (*cur) {
        char* end;
        const double value = std::strtod(cur, &end);
        if (end == cur) throw std::runtime_error("invalid numeric row");
        values.push_back(value);
        if (!*end || *end == '\r') break;
        if (*end != ',') throw std::runtime_error("bad delimiter");
        cur = end + 1;
    }
    return values;
}

int state(const Point& point, const std::vector<double>& pose, const BeamScan& scan, double radius) {
    const double dx = point.x - pose[1], dy = point.y - pose[2];
    const double distance = std::hypot(dx, dy);
    if (distance > 30.0 + radius || scan.ranges.empty()) return 2;
    const double bearing = std::remainder(std::atan2(dy, dx) - pose[3], 2*pi);
    const double half = distance <= radius ? pi : std::asin(radius/distance);
    int surface = 0, clear = 0;
    for (int turn = -1; turn <= 1; ++turn) {
        if (distance <= radius && turn != 0) continue;
        const double center = bearing + turn * 2*pi;
        const int left = distance <= radius ? 0 : std::max(0, int(std::ceil((center-half-scan.start)/scan.step - 1e-9)));
        const int right = distance <= radius ? int(scan.ranges.size())-1 : std::min(int(scan.ranges.size())-1, int(std::floor((center+half-scan.start)/scan.step + 1e-9)));
        for (int j = left; j<=right; ++j) {
            const double measured = scan.ranges[j];
            if (!std::isfinite(measured) || measured < 0.05 || measured > 30.0) continue;
            const double delta = scan.start + j*scan.step - bearing;
            const double projection = distance * std::cos(delta);
            const double perp = distance * std::sin(delta);
            const double radicand = radius*radius - perp*perp;
            if (radicand < 0.) continue;
            const double half_chord = std::sqrt(radicand);
            if (projection + half_chord < 0) continue;
            if (std::abs(measured-projection) <= half_chord) ++surface;
            else if (measured >= projection + half_chord + .25) ++clear;
        }
    }
    return surface >= 3 ? 1 : (surface == 0 && clear >= 3 ? 0 : 2);
}

int main(int argc, char** argv) {
    if (argc != 6) return 2;
    std::ifstream poses(argv[1]), ranges(argv[2]), sites(argv[3]);
    std::ofstream out(argv[4]);
    const double radius = std::stod(argv[5]);
    if (!poses || !ranges || !sites || !out) throw std::runtime_error("missing input or output");
    Point p; std::vector<Point> points;
    while (sites >> p.x >> p.y) points.push_back(p);
    std::string a, b;
    out.precision(17);
    while (std::getline(poses,a)) {
        if (!std::getline(ranges,b)) throw std::runtime_error("missing native scan");
        const auto pose = parse(a), raw = parse(b);
        if (pose.size()!=4 || raw.size()<4 || pose[0]!=raw[0] || raw.size()!=size_t(raw[3])+4) throw std::runtime_error("mismatched timestamp or row");
        BeamScan scan{raw[1],raw[2],{raw.begin()+4,raw.end()}};
        if (scan.step <= 0) throw std::runtime_error("angle increment must be positive");
        out << static_cast<long long>(pose[0]) << ',';
        for (const auto& pt:points) out << state(pt,pose,scan,radius);
        out << '\n';
    }
    if (std::getline(ranges,b)) throw std::runtime_error("unmatched extra scan rows");
    return 0;
}
