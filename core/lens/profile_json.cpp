#include "lens/profile_json.h"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>

namespace opticalfx {
namespace {

struct Value {
    enum Type { Object, Array, String, Number } type;
    std::map<std::string, Value> object;
    std::vector<Value> array;
    std::string string;
    double number = 0;
};

class Parser {
public:
    explicit Parser(const std::string& input) : input_(input) {}
    Value Parse() {
        Value result = ParseValue();
        Space();
        if (pos_ != input_.size()) Fail();
        return result;
    }
private:
    const std::string& input_;
    size_t pos_ = 0;
    [[noreturn]] void Fail() const { throw std::invalid_argument("Invalid profile JSON"); }
    void Space() { while (pos_ < input_.size() && (input_[pos_] == ' ' || input_[pos_] == '\n' ||
                    input_[pos_] == '\r' || input_[pos_] == '\t')) ++pos_; }
    bool Take(char c) { Space(); if (pos_ < input_.size() && input_[pos_] == c) { ++pos_; return true; } return false; }
    std::string ParseString() {
        if (!Take('"')) Fail();
        std::string out;
        while (pos_ < input_.size()) {
            char c = input_[pos_++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20) Fail();
            if (c == '\\') {
                if (pos_ == input_.size()) Fail();
                c = input_[pos_++];
                if (c == 'n') c = '\n'; else if (c == 'r') c = '\r';
                else if (c == 't') c = '\t'; else if (c == 'b') c = '\b';
                else if (c == 'f') c = '\f';
                else if (c != '"' && c != '\\' && c != '/') Fail();
            }
            out += c;
        }
        Fail();
    }
    Value ParseValue() {
        Space();
        if (Take('{')) {
            Value v{Value::Object};
            if (Take('}')) return v;
            do {
                const std::string key = ParseString();
                if (!Take(':')) Fail();
                if (!v.object.emplace(key, ParseValue()).second) Fail();
            } while (Take(','));
            if (!Take('}')) Fail();
            return v;
        }
        if (Take('[')) {
            Value v{Value::Array};
            if (Take(']')) return v;
            do { v.array.push_back(ParseValue()); } while (Take(','));
            if (!Take(']')) Fail();
            return v;
        }
        if (pos_ < input_.size() && input_[pos_] == '"') {
            Value v{Value::String}; v.string = ParseString(); return v;
        }
        const char* start = input_.c_str() + pos_;
        char* end = nullptr;
        const double n = std::strtod(start, &end);
        if (end == start || !std::isfinite(n)) Fail();
        const std::string token(start, static_cast<size_t>(end - start));
        // strtod accepts spellings that JSON does not.
        const std::string legal = "-0123456789.eE+";
        if (token.find_first_not_of(legal) != std::string::npos || token.front() == '+' ||
            token.front() == '.' || token.back() == '.') Fail();
        pos_ += token.size();
        Value v{Value::Number}; v.number = n; return v;
    }
};

void Fields(const Value& v, std::initializer_list<const char*> names) {
    if (v.type != Value::Object || v.object.size() != names.size())
        throw std::invalid_argument("Unexpected profile fields");
    for (const char* name : names)
        if (!v.object.count(name)) throw std::invalid_argument("Unexpected profile fields");
}
const Value& Field(const Value& v, const char* name) { return v.object.at(name); }
double Number(const Value& v) {
    if (v.type != Value::Number) throw std::invalid_argument("Expected profile number");
    return v.number;
}
float Float(const Value& v) {
    const double n = Number(v);
    const float f = static_cast<float>(n);
    if (!std::isfinite(f)) throw std::invalid_argument("Profile number out of range");
    return f;
}
int Int(const Value& v) {
    const double n = Number(v);
    if (n != std::floor(n) || n < -1000000000 || n > 1000000000)
        throw std::invalid_argument("Expected profile integer");
    return static_cast<int>(n);
}
std::string String(const Value& v) {
    if (v.type != Value::String) throw std::invalid_argument("Expected profile string");
    return v.string;
}
LinearRgbSpace Space(const Value& v) {
    const auto name = String(v);
    if (name == "ACEScg") return LinearRgbSpace::ACEScg;
    if (name == "Rec.709") return LinearRgbSpace::Rec709;
    throw std::invalid_argument("Unsupported profile color space");
}
const char* SpaceName(LinearRgbSpace v) {
    if (v == LinearRgbSpace::ACEScg) return "ACEScg";
    if (v == LinearRgbSpace::Rec709) return "Rec.709";
    throw std::invalid_argument("Unsupported profile color space");
}
void Shape(const Value& v, int& width, int& height) {
    if (v.type != Value::Array || v.array.size() != 2) throw std::invalid_argument("Invalid profile shape");
    height = Int(v.array[0]); width = Int(v.array[1]);
    if (width <= 0 || height <= 0) throw std::invalid_argument("Invalid profile shape");
}
void Header(const Value& v, const char* model) {
    if (Int(Field(v, "version")) != 1 || String(Field(v, "model")) != model)
        throw std::invalid_argument("Unsupported profile model or version");
}
std::ostringstream Writer() { std::ostringstream s; s << std::setprecision(9); return s; }

} // namespace

std::string SaveGhostProfileJson(const GhostProfileDocument& p) {
    if (p.width <= 0 || p.height <= 0 || p.ghosts.empty()) throw std::invalid_argument("Invalid ghost profile");
    auto s = Writer();
    s << "{\"version\":1,\"model\":\"geometric_ghosts\",\"shape\":[" << p.height << ',' << p.width
      << "],\"color_space\":\"" << SpaceName(p.color_space) << "\",\"ghosts\":[";
    for (size_t i = 0; i < p.ghosts.size(); ++i) {
        const Ghost& g = p.ghosts[i];
        if (!std::isfinite(g.position_factor) || !std::isfinite(g.radius_px) || g.radius_px <= 0 ||
            !std::isfinite(g.intensity) || g.intensity < 0 || !std::isfinite(g.tint.x) ||
            !std::isfinite(g.tint.y) || !std::isfinite(g.tint.z)) throw std::invalid_argument("Invalid ghost profile");
        if (i) s << ',';
        s << "{\"position_factor\":" << g.position_factor << ",\"radius_px\":" << g.radius_px
          << ",\"tint\":[" << g.tint.x << ',' << g.tint.y << ',' << g.tint.z
          << "],\"intensity\":" << g.intensity << '}';
    }
    s << "]}\n"; return s.str();
}

GhostProfileDocument LoadGhostProfileJson(const std::string& json) {
    const Value v = Parser(json).Parse();
    Fields(v, {"version", "model", "shape", "ghosts", "color_space"});
    Header(v, "geometric_ghosts");
    GhostProfileDocument p;
    Shape(Field(v, "shape"), p.width, p.height); p.color_space = Space(Field(v, "color_space"));
    const Value& ghosts = Field(v, "ghosts");
    if (ghosts.type != Value::Array || ghosts.array.empty()) throw std::invalid_argument("Empty ghost profile");
    for (const Value& item : ghosts.array) {
        Fields(item, {"position_factor", "radius_px", "tint", "intensity"});
        const Value& tint = Field(item, "tint");
        if (tint.type != Value::Array || tint.array.size() != 3) throw std::invalid_argument("Invalid ghost tint");
        p.ghosts.push_back({Float(Field(item, "position_factor")), Float(Field(item, "radius_px")),
                            {Float(tint.array[0]), Float(tint.array[1]), Float(tint.array[2])},
                            Float(Field(item, "intensity"))});
    }
    SaveGhostProfileJson(p); return p;
}

std::string SaveBokehProfileJson(const BokehProfile& p) {
    if (p.width <= 0 || p.height <= 0 || !std::isfinite(p.aperture.radius) || p.aperture.radius < 0 ||
        p.aperture.radius > 16 || p.aperture.blades < 0 || p.aperture.blades > 16 ||
        !std::isfinite(p.aperture.rotation_degrees) || !std::isfinite(p.aperture.roundness) ||
        p.aperture.roundness < 0 || p.aperture.roundness > 1 || !std::isfinite(p.cat_eye) ||
        p.cat_eye < 0 || p.cat_eye > 1 || !std::isfinite(p.gain) || p.gain < 0 ||
        !std::isfinite(p.low) || !std::isfinite(p.high) || p.high <= p.low)
        throw std::invalid_argument("Invalid bokeh profile");
    auto s = Writer();
    s << "{\"version\":1,\"model\":\"fixed_radius_bokeh\",\"shape\":[" << p.height << ',' << p.width
      << "],\"radius\":" << p.aperture.radius << ",\"cat_eye\":" << p.cat_eye
      << ",\"gain\":" << p.gain << ",\"blades\":" << p.aperture.blades
      << ",\"rotation\":" << p.aperture.rotation_degrees << ",\"roundness\":" << p.aperture.roundness
      << ",\"low\":" << p.low << ",\"high\":" << p.high
      << ",\"color_space\":\"" << SpaceName(p.color_space) << "\"}\n";
    return s.str();
}

BokehProfile LoadBokehProfileJson(const std::string& json) {
    const Value v = Parser(json).Parse();
    Fields(v, {"version", "model", "shape", "radius", "cat_eye", "gain", "blades", "rotation",
               "roundness", "low", "high", "color_space"});
    Header(v, "fixed_radius_bokeh");
    BokehProfile p;
    Shape(Field(v, "shape"), p.width, p.height);
    p.aperture.radius = Float(Field(v, "radius")); p.cat_eye = Float(Field(v, "cat_eye"));
    p.gain = Float(Field(v, "gain")); p.aperture.blades = Int(Field(v, "blades"));
    p.aperture.rotation_degrees = Float(Field(v, "rotation"));
    p.aperture.roundness = Float(Field(v, "roundness"));
    p.low = Float(Field(v, "low")); p.high = Float(Field(v, "high"));
    p.color_space = Space(Field(v, "color_space"));
    SaveBokehProfileJson(p); return p;
}

} // namespace opticalfx
