#include "Taskflow/JSONUtils.h"
#include "Taskflow/ProgramOperatorMapping.h"
#include "llvm/Support/raw_ostream.h"

using namespace orbit::taskflow;
namespace j = llvm::json;

int main() {
  auto sourceJSON = j::parse(R"JSON({
    "schema":"orbit.program-operator-source.v1",
    "source_id":"0000000000000000000000000000000000000000000000000000000000000000",
    "numerical_contract":"structural-fixture-not-arithmetic-proof",
    "bindings":[{"id":"fixture","file":"fixture.cpp",
      "sha256":"0000000000000000000000000000000000000000000000000000000000000000",
      "symbol":"fixture"}],
    "values":[
      {"id":"x","dtype":"f32","shape":[2,6],"role":"input","layout":"row_major"},
      {"id":"y","dtype":"f32","shape":[2,6],"role":"output","layout":"row_major"}],
    "operators":[{"id":"copy","kind":"copy","binding":"fixture",
      "source_ordinal":0,"inputs":["x"],"outputs":["y"],"dependencies":[],"attributes":{}}]
  })JSON");
  auto catalogue = j::parse(R"JSON({
    "execution_registration_identity":"fixture-layout-registration",
    "implementations":[{"id":"packed","execution_variant":{
      "runtime_context_identity":"fixture-context","dataflow":"fixture-synchronous",
      "residence_policy":"fixture-ABI-lifetime","replicas":1,
      "work_distribution":"single-invocation","resource_demands":{"cpu":1}},
      "storage":{"prepared_weight_copies":[{
        "source_value":"x","allocation_id":"packed-x","memory":"abi","dtype":"f32",
        "bytes":48,"replaces_source_physical_copy":true,"host_device_same_allocation":true,
        "source_offsets":[0,0],"source_extents":[2,6],
        "physical_shape":[3,2,2],"physical_offsets":[0,0,0],"strides":[4,2,1],
        "physical_layout":{"kind":"split-permutation","axis_factors":[[2],[3,2]],
                           "axis_order":[1,0,2]}
      }]}}]
  })JSON");
  if (!sourceJSON || !catalogue) {
    if (!sourceJSON)
      llvm::consumeError(sourceJSON.takeError());
    if (!catalogue)
      llvm::consumeError(catalogue.takeError());
    return 1;
  }
  std::string error, identity;
  unsigned checks = 0;
  auto require = [&](bool ok, const char *message) {
    ++checks;
    if (!ok)
      llvm::errs() << message << ": " << error << "\n";
    return ok;
  };
  std::shared_ptr<ProgramOperatorSource> source;
  if (!require(parseProgramOperatorSource(*sourceJSON, source, error),
               "parse rank-two source fixture"))
    return 1;
  ProgramOperatorImplementation impl;
  impl.id = "packed";
  impl.sourceId = source->sourceId;
  impl.artifactIdentity = "fixture-artifact";
  impl.entrypoint = "fixture-packed-copy";
  impl.inputs = {0};
  impl.outputs = {1};
  impl.operators = {0};
  std::map<std::string, ProgramOperatorExecutionVariant> registrations;
  auto parse = [&](const j::Value &value) {
    error.clear();
    return parseProgramOperatorMappingRegistrations(*source, value, {impl},
                                                     identity, registrations, error);
  };
  auto fragment = [](j::Value &value) -> j::Object & {
    return *value.getAsObject()->getArray("implementations")->front()
        .getAsObject()->getObject("storage")->getArray("prepared_weight_copies")
        ->front().getAsObject();
  };
  if (!require(parse(*catalogue), "axis_factors registration parses"))
    return 1;
  const auto layout = *registrations.at("packed").packedInputs.front()
                           .fragments.front().physicalLayout;
  uint64_t offset = 0;
  if (!require(identity == "fixture-layout-registration" &&
                   layout.logicalShape() == std::vector<uint64_t>({2, 6}) &&
                   layout.physicalShape() == std::vector<uint64_t>({3, 2, 2}) &&
                   layout.logicalToPhysical({1, 2}, offset, error) && offset == 6,
               "registration preserves source shape and exact address formula"))
    return 1;
  ProgramOperatorMapping mapping;
  mapping.registrationIdentity = identity;
  mapping.variants.push_back(registrations.at("packed"));
  auto serialized = serializeProgramOperatorMapping(mapping);
  const auto *serializedLayout = serialized.getAsObject()->getArray("variants")
      ->front().getAsObject()->getArray("packed_inputs")->front().getAsObject()
      ->getArray("fragments")->front().getAsObject()->getObject("physical_layout");
  if (!require(serializedLayout && serializedLayout->getArray("axis_factors") &&
                   serializedLayout->getArray("axis_order") &&
                   !serializedLayout->get("inner_factors"),
               "serialization retains canonical factorization"))
    return 1;

  auto inner = copyJSONWithoutFields(*catalogue);
  auto &innerFragment = fragment(inner);
  innerFragment["physical_shape"] = j::Array{3, 2, 2, 1};
  innerFragment["physical_offsets"] = j::Array{0, 0, 0, 0};
  innerFragment["strides"] = j::Array{4, 2, 1, 1};
  innerFragment["physical_layout"] = j::Object{
      {"kind", "split-permutation"}, {"inner_factors", j::Array{1, 2}},
      {"axis_order", j::Array{2, 0, 3, 1}}};
  if (!require(parse(inner), "inner_factors convenience registration parses"))
    return 1;

  auto reject = [&](const std::function<void(j::Object &, j::Object &)> &change,
                    const char *message) {
    auto changed = copyJSONWithoutFields(*catalogue);
    auto &f = fragment(changed);
    auto &l = *f.getObject("physical_layout");
    change(f, l);
    const bool accepted = parse(changed);
    return require(!accepted && !error.empty(), message);
  };
  if (!reject([](auto &, auto &l) { l["inner_factors"] = j::Array{1, 2}; },
              "conflicting factor schemas rejected") ||
      !reject([](auto &, auto &l) { l["axis_factors"] = j::Array{j::Array{2}, j::Array{2, 2}}; },
              "factor products must match unchanged source extents") ||
      !reject([](auto &, auto &l) { l["axis_factors"] = j::Array{j::Array{2}, j::Array{0, 6}}; },
              "zero factors rejected") ||
      !reject([](auto &, auto &l) { l["axis_factors"] = j::Array{j::Array{2}, 6}; },
              "factor lists must be arrays") ||
      !reject([](auto &, auto &l) { l["axis_factors"] = "opaque"; },
              "factor schema must have expected type") ||
      !reject([](auto &, auto &l) { l["axis_order"] = j::Array{1, 1, 2}; },
              "duplicate axes rejected") ||
      !reject([](auto &, auto &l) { l["axis_order"] = j::Array{1, -1, 2}; },
              "negative axes rejected") ||
      !reject([](auto &, auto &l) { l["axis_order"] = j::Array{1, 0, 3}; },
              "out of range axes rejected") ||
      !reject([](auto &, auto &l) { l["axis_order"] = j::Array{1, 0, 2.5}; },
              "noninteger axes rejected") ||
      !reject([](auto &, auto &l) { l["kind"] = "opaque-packed"; },
              "unsupported layout kind rejected") ||
      !reject([](auto &, auto &l) { l["padding"] = 8; },
              "unknown physical layout options rejected") ||
      !reject([](auto &f, auto &) { f["physical_shape"] = j::Array{2, 3, 2}; },
              "physical dimensions must match typed map") ||
      !reject([](auto &f, auto &) { f["physical_offsets"] = j::Array{0, 1, 0}; },
              "typed layouts reject implicit padding offsets") ||
      !reject([](auto &f, auto &) { f["strides"] = j::Array{5, 2, 1}; },
              "typed layout requires exact dense strides") ||
      !reject([](auto &f, auto &) { f["bytes"] = 47; },
              "insufficient allocation bytes rejected") ||
      !reject([](auto &f, auto &) { f["bytes"] = 52; },
              "unrepresented extra allocation bytes rejected") ||
      !reject([](auto &f, auto &) { f["source_offsets"] = j::Array{1, 0}; },
              "source region must remain within source bounds") ||
      !reject([](auto &f, auto &) { f["source_extents"] = j::Array{3, 4}; },
              "same element count cannot hide changed logical source shape") ||
      !reject([](auto &f, auto &) { f["source_value"] = "y"; },
              "packing cannot bind an output instead of actual readonly input") ||
      !reject([](auto &f, auto &) { f["physical_layout"] = "opaque"; },
              "physical layout field must be an object"))
    return 1;

  // Switch the parsed source itself after all legacy tests: the 2x6 fixture is
  // intentionally an integer layout and cannot be described by an F2 map.
  auto linearSourceJSON = copyJSONWithoutFields(*sourceJSON);
  for (auto &value : *linearSourceJSON.getAsObject()->getArray("values"))
    (*value.getAsObject())["shape"] = j::Array{4, 4};
  if (!require(parseProgramOperatorSource(linearSourceJSON, source, error),
               "parse actual 4x4 source for linear registration"))
    return 1;
  auto linearCatalogue = copyJSONWithoutFields(*catalogue);
  auto &linearFragment = fragment(linearCatalogue);
  linearFragment["bytes"] = 64;
  linearFragment["source_extents"] = j::Array{4, 4};
  linearFragment["physical_shape"] = j::Array{4, 4};
  linearFragment["physical_offsets"] = j::Array{0, 0};
  linearFragment["strides"] = j::Array{4, 1};
  linearFragment["physical_layout"] = j::Object{
      {"kind", "linear"}, {"physical_shape", j::Array{4, 4}},
      {"logical_shape", j::Array{4, 4}}, {"bases", j::Array{1, 2, 5, 10}}};
  if (!require(parse(linearCatalogue), "linear XOR layout registration parses"))
    return 1;
  const auto &linearLayout = *registrations.at("packed").packedInputs.front()
                                  .fragments.front().physicalLayout;
  if (!require(linearLayout.isLinearLayout() &&
                   linearLayout.logicalShape() == std::vector<uint64_t>({4, 4}) &&
                   linearLayout.physicalShape() == std::vector<uint64_t>({4, 4}),
               "linear registration retains physical and logical dimensions"))
    return 1;
  for (uint64_t row = 0; row < 4; ++row)
    for (uint64_t column = 0; column < 4; ++column) {
      std::vector<uint64_t> logical;
      if (!require(linearLayout.physicalToLogical(row * 4 + column, logical, error) &&
                       logical == std::vector<uint64_t>({row, column ^ row}) &&
                       linearLayout.logicalToPhysical({row, column}, offset, error) &&
                       offset == row * 4 + (column ^ row),
                   "linear parser preserves independent physical-to-logical XOR oracle"))
        return 1;
    }
  mapping.variants = {registrations.at("packed")};
  serialized = serializeProgramOperatorMapping(mapping);
  serializedLayout = serialized.getAsObject()->getArray("variants")
      ->front().getAsObject()->getArray("packed_inputs")->front().getAsObject()
      ->getArray("fragments")->front().getAsObject()->getObject("physical_layout");
  if (!require(serializedLayout && serializedLayout->getString("kind") == "linear" &&
                   serializedLayout->getArray("physical_shape") &&
                   serializedLayout->getArray("logical_shape") &&
                   serializedLayout->getArray("bases") &&
                   !serializedLayout->get("axis_factors") &&
                   !serializedLayout->get("axis_order"),
               "linear serialization retains canonical kind, dimensions and bases"))
    return 1;
  const auto &serializedBases = *serializedLayout->getArray("bases");
  const auto &serializedPhysical = *serializedLayout->getArray("physical_shape");
  const auto &serializedLogical = *serializedLayout->getArray("logical_shape");
  if (!require(serializedBases.size() == 4 &&
                   serializedBases[0].getAsInteger() == 1 &&
                   serializedBases[1].getAsInteger() == 2 &&
                   serializedBases[2].getAsInteger() == 5 &&
                   serializedBases[3].getAsInteger() == 10 &&
                   serializedPhysical.size() == 2 &&
                   serializedPhysical[0].getAsInteger() == 4 &&
                   serializedPhysical[1].getAsInteger() == 4 &&
                   serializedLogical.size() == 2 &&
                   serializedLogical[0].getAsInteger() == 4 &&
                   serializedLogical[1].getAsInteger() == 4,
               "normalized linear serialization preserves exact basis columns"))
    return 1;
  auto rejectLinear = [&](const std::function<void(j::Object &, j::Object &)> &change,
                          const char *message) {
    auto changed = copyJSONWithoutFields(linearCatalogue);
    auto &f = fragment(changed);
    auto &l = *f.getObject("physical_layout");
    change(f, l);
    const bool accepted = parse(changed);
    return require(!accepted && !error.empty(), message);
  };
  if (!rejectLinear([](auto &, auto &l) { l["logical_shape"] = j::Array{2, 8}; },
                    "linear logical dimensions must match actual source extents") ||
      !rejectLinear([](auto &f, auto &) { f["source_extents"] = j::Array{2, 8}; },
                    "linear storage cannot replace actual source with reshaped extents") ||
      !rejectLinear([](auto &, auto &l) { l["bases"] = j::Array{1, 2, 1, 2}; },
                    "nonbijective linear basis rejected by dense storage wrapper") ||
      !rejectLinear([](auto &, auto &l) { l["physical_shape"] = j::Array{16}; },
                    "linear physical dimensions must match allocation shape") ||
      !rejectLinear([](auto &, auto &l) { l["bases"] = j::Array{1, 2, 5}; },
                    "linear basis count must match physical bit count") ||
      !rejectLinear([](auto &, auto &l) { l["bases"] = j::Array{1, 2, 5, 16}; },
                    "linear basis bits cannot exceed logical shape") ||
      !rejectLinear([](auto &, auto &l) { l["bases"] = j::Array{1, 2, 5, -1}; },
                    "negative linear basis rejected") ||
      !rejectLinear([](auto &, auto &l) { l["bases"] = j::Array{1, 2, 5, 10.5}; },
                    "noninteger linear basis rejected") ||
      !rejectLinear([](auto &, auto &l) { l["bases"] = "opaque"; },
                    "linear basis must be an integer array") ||
      !rejectLinear([](auto &, auto &l) { l["padding"] = 1; },
                    "unknown linear layout key rejected") ||
      !rejectLinear([](auto &, auto &l) { l["axis_order"] = j::Array{0, 1}; },
                    "linear kind rejects integer permutation schema keys") ||
      !rejectLinear([](auto &f, auto &) { f["strides"] = j::Array{5, 1}; },
                    "linear kind still requires actual dense allocation strides") ||
      !rejectLinear([](auto &f, auto &) { f["physical_offsets"] = j::Array{0, 1}; },
                    "linear kind rejects implicit physical padding"))
    return 1;
  llvm::outs() << "typed layout registration: " << checks << " checks PASS\n";
}
