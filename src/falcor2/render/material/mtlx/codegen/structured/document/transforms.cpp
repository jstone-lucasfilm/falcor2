// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "transforms.h"
#include "loader.h"
#include "passes/default_geomprops.h"
#include "passes/shared_closures.h"

#include "falcor2/core/error.h"

#include <MaterialXCore/Document.h>

namespace falcor::mtlx::structured {

void apply_document_transforms(
    DocumentTransformPass requested,
    MaterialX::Document& document,
    const MaterialX::TypedElementPtr& root,
    std::span<const MaterialX::OutputPtr> additional_outputs,
    [[maybe_unused]] const EditableInputPredicate& is_editable,
    [[maybe_unused]] MovedInputPaths& moved_inputs,
    const std::unordered_set<const MaterialX::Element*>& validated_library_elements
)
{
    const DocumentTransformPass unknown_passes = requested & ~DocumentTransformPass::all;
    FALCOR_CHECK(
        unknown_passes == DocumentTransformPass::none,
        "Structured MaterialX requested unknown document-transform bits 0x{:x}.",
        static_cast<uint32_t>(unknown_passes)
    );

    // Before geomprop materialization, so a copied closure's defaulted inputs are
    // materialized like the original's.
    std::unordered_set<const MaterialX::Element*> mutated_graphs;
    if (is_set(requested, DocumentTransformPass::split_shared_closures_by_layering_context))
        document_passes::split_shared_closures_by_layering_context(document, root, &mutated_graphs);
    if (is_set(requested, DocumentTransformPass::materialize_default_geomprops))
        document_passes::materialize_default_geomprops(document, root, additional_outputs, &mutated_graphs);

    // Library children validated at load are still valid unless a pass above
    // mutated them; everything else is validated again.
    std::unordered_set<const MaterialX::Element*> still_valid;
    for (const MaterialX::Element* element : validated_library_elements) {
        if (!mutated_graphs.contains(element))
            still_valid.insert(element);
    }
    std::string validation_message;
    FALCOR_CHECK(
        validate_document(document, still_valid, &validation_message),
        "Structured MaterialX document-transform validation failed:\n{}",
        validation_message
    );
}

} // namespace falcor::mtlx::structured
