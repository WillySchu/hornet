"""Type descriptors: static data describing a type, which the runtime's printer (runtime/format.c) and its
deep copy (runtime/deep_copy.c) walk. The first word is the kind's tag, with flags above it: whether a
value holds a slice, dict, or pointer that a copy follows (DEEP), and whether it may hold a pointer at all
(HOLDS: how its copy is allocated)."""

from ir.errors import IRError
from typesys import Type, TypeKind, field_offsets, holds_pointers, type_byte_width

# Kind tags; the source of truth for runtime/generate_typedesc_header.py.
_TYPEDESC_INT = 0
_TYPEDESC_BOOL = 1
_TYPEDESC_STR = 2
_TYPEDESC_ARRAY = 3
_TYPEDESC_SLICE = 4
_TYPEDESC_STRUCT = 5
_TYPEDESC_INT8 = 6
_TYPEDESC_UINT8 = 7
_TYPEDESC_SUM = 9
_TYPEDESC_POINTER = 10
_TYPEDESC_DICT = 11
_TYPEDESC_INT32 = 12
_TYPEDESC_NONE = 13  # a sum type's `none` variant
_TYPEDESC_ENUM = 14
_TYPEDESC_CLOSED = 15  # what a receive gives once its channel is closed
_TYPEDESC_CHAN = 16  # printed as its type
_TYPEDESC_MASK = 0xff  # (of the first word: the tag, below the flags)
_TYPEDESC_DEEP = 0x100
_TYPEDESC_HOLDS = 0x200

_DESCRIBED = {TypeKind.INT, TypeKind.INT8, TypeKind.UINT8, TypeKind.INT32, TypeKind.BOOL, TypeKind.STR,
              TypeKind.ARRAY, TypeKind.SLICE, TypeKind.STRUCT, TypeKind.SUM, TypeKind.NONE, TypeKind.CLOSED,
              TypeKind.CHAN, TypeKind.ENUM, TypeKind.POINTER, TypeKind.DICT}


def _deep(t: Type, structs: dict, sums: dict, seen: set) -> bool:
    """Whether a value of `t` holds a slice, a dict, or a pointer: what a deep copy follows."""
    if t.kind in (TypeKind.SLICE, TypeKind.DICT, TypeKind.POINTER):
        return True
    if t.kind == TypeKind.ARRAY:
        return _deep(t.element_type, structs, sums, seen)
    if t.kind == TypeKind.STRUCT and t.struct_name not in seen:
        seen.add(t.struct_name)
        return any(_deep(f, structs, sums, seen) for f in structs[t.struct_name].fields.values())
    if t.kind == TypeKind.SUM:
        return any(_deep(v, structs, sums, seen) for v in sums[t.sum_type_name].variants)
    return False


def type_descriptor(ir_program, t: Type, in_progress: dict = None) -> str:
    """The label of `t`'s descriptor, built once per program (recursive types refer back by label)."""
    cache = ir_program.__dict__.setdefault('_type_descriptor_labels', {})
    if t in cache:
        return cache[t]
    in_progress = {} if in_progress is None else in_progress
    if t in in_progress:
        return in_progress[t]
    ids, structs, sums = ir_program.ids, ir_program.struct_registry, ir_program.sum_type_registry
    label = ids.new_label("typedesc")
    in_progress[t] = label

    def name() -> str:
        name_label = ids.new_label("typedesc_name")
        ir_program.string_literals.append((name_label, str(t)))
        return name_label

    def width(x: Type) -> int:
        return type_byte_width(x, structs, sums)

    scalar_tags = {Type.INT8: _TYPEDESC_INT8, Type.UINT8: _TYPEDESC_UINT8, Type.INT32: _TYPEDESC_INT32}
    if t in scalar_tags:
        words = [scalar_tags[t]]
    elif t.kind == TypeKind.INT:
        words = [_TYPEDESC_INT]
    elif t.kind == TypeKind.BOOL:
        words = [_TYPEDESC_BOOL]
    elif t.kind == TypeKind.STR:
        words = [_TYPEDESC_STR]
    elif t.kind == TypeKind.ARRAY:
        words = [_TYPEDESC_ARRAY, name(), type_descriptor(ir_program, t.element_type, in_progress), t.size,
                 width(t.element_type)]
    elif t.kind == TypeKind.SLICE:
        words = [
            _TYPEDESC_SLICE,
            name(),
            type_descriptor(ir_program, t.element_type, in_progress),
            width(t.element_type),
        ]
    elif t.kind == TypeKind.STRUCT:
        words = [_TYPEDESC_STRUCT, name(), len(structs[t.struct_name].fields)]
        offsets = field_offsets(t.struct_name, structs, sums)
        for field_name, field_type in structs[t.struct_name].fields.items():
            field_label = ids.new_label("typedesc_fname")
            ir_program.string_literals.append((field_label, field_name))
            words += [field_label, type_descriptor(ir_program, field_type, in_progress), offsets[field_name]]
    elif t.kind == TypeKind.SUM:  # [tag, variant count, variant descriptors...]; the payload at SUM_PAYLOAD_OFFSET
        variants = sums[t.sum_type_name].variants
        words = [_TYPEDESC_SUM, len(variants)] + [type_descriptor(ir_program, v, in_progress) for v in variants]
    elif t.kind == TypeKind.NONE:
        words = [_TYPEDESC_NONE]
    elif t.kind == TypeKind.CLOSED:
        words = [_TYPEDESC_CLOSED]
    elif t.kind == TypeKind.CHAN:  # [tag, name]
        words = [_TYPEDESC_CHAN, name()]
    elif t.kind == TypeKind.ENUM:  # [tag, name, member count, member names...]
        members = ir_program.enum_registry[t.enum_name].members
        words = [_TYPEDESC_ENUM, name(), len(members)]
        for member in members:
            member_label = ids.new_label("typedesc_member")
            ir_program.string_literals.append((member_label, member))
            words.append(member_label)
    elif t.kind == TypeKind.POINTER:  # [tag, target descriptor (0: none), target width]; printed as an address
        target = t.element_type
        described = target.kind in _DESCRIBED
        words = [_TYPEDESC_POINTER, type_descriptor(ir_program, target, in_progress) if described else 0,
                 width(target) if described else 0]
    elif t.kind == TypeKind.DICT:  # [tag, name, key descriptor, key width, value descriptor, value width]
        # (Where a bucket holds the key and the value is in the dict's own header.)
        words = [_TYPEDESC_DICT, name(), type_descriptor(ir_program, t.key_type, in_progress), width(t.key_type),
                 type_descriptor(ir_program, t.element_type, in_progress), width(t.element_type)]
    else:
        raise IRError(f"No type descriptor rule for: {t}")
    words[0] |= (_TYPEDESC_DEEP * _deep(t, structs, sums, set())) | (_TYPEDESC_HOLDS * holds_pointers(t, structs, sums))
    ir_program.type_descriptors.append((label, words))
    cache[t] = label
    return label
