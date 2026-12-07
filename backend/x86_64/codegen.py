"""x86-64 backend driver: per-function register allocation, instruction selection, frame layout, prologue/epilogue.

Frame: saved rbp, then the callee-saved registers this function uses, then slots, then
outgoing stack arguments at %rsp. Saved registers plus slots are a multiple of 16 bytes.
"""


import dataclasses
from typing import Dict, List, Optional

from backend.x86_64.arrays_slices_lowering import ArraysSlicesLoweringMixin
from backend.x86_64.assembly_ast import (
    AsmFunction,
    AsmProgram,
    CallInstr,
    CmpQ,
    Directive,
    FrameSlot,
    Imm,
    Instruction,
    Ja,
    Label,
    LeaQFrame,
    LeaQFrameSlot,
    Leave,
    Memory,
    Mov,
    MovQ,
    Pop,
    Push,
    Register,
    Ret,
    SubQ,
)
from backend.x86_64.calling_convention import STACK_PROBE_FROM, SYSV, Abi, abi_for
from backend.x86_64.emitter import Emitter
from backend.x86_64.peephole import optimize_asm
from ir.ir import IRCall, IRFunction, IRProgram
from backend.x86_64.ir_lowering import InstructionSelector
from backend.common.frame import GUARD_PROBE_FROM, Frame
from backend.common.regalloc import allocate_registers
from backend.x86_64.scalars_lowering import ScalarsLoweringMixin
from backend.x86_64.utils import as_qword_register
from target import Target


# IR -> assembly AST

class CodeGenerator(
        ArraysSlicesLoweringMixin,
        ScalarsLoweringMixin):
    """Lowers an IRProgram to an AsmProgram."""

    def __init__(self, abi: Abi = SYSV):
        self.abi = abi
        self._saved_registers: List[str] = []
        self._slot_offsets: Dict[int, int] = {}  # slot id -> %rbp offset, once the frame is laid out
        self._register_assignment: Dict[int, str] = {}
        self.allocation_log = None  # set to a list to record (ir, temp homes, params, assignment) per function
        self.frame = None  # Frame of the function being lowered
        # fail labels reset per function; message labels cached per program
        self._bounds_check_fail_blocks = []
        self._bounds_check_message_labels = {}
        self.ir_program: Optional[IRProgram] = None

    @staticmethod
    def _referenced_slots(instructions: List[Instruction]) -> set:
        used = set()
        for instr in instructions:
            if isinstance(instr, LeaQFrameSlot):
                used.add(instr.slot)
                continue
            for f in dataclasses.fields(instr):
                value = getattr(instr, f.name)
                if isinstance(value, FrameSlot):
                    used.add(value.slot)
        return used

    def _patch_frame_slots(self, instructions: List[Instruction]) -> None:
        """Replace logical slot placeholders with resolved frame offsets."""
        for i, instr in enumerate(instructions):
            if isinstance(instr, LeaQFrameSlot):
                instructions[i] = LeaQFrame(offset=self._slot_offsets[instr.slot], dst=instr.dst)
                continue
            for f in dataclasses.fields(instr):
                value = getattr(instr, f.name)
                if isinstance(value, FrameSlot):
                    setattr(instr, f.name, Memory('rbp', self._slot_offsets[value.slot] + value.extra_offset))

    def generate(self, ir_program: IRProgram) -> AsmProgram:
        """Lower every function in `ir_program`."""
        self.ir_program = ir_program
        asm_functions = [self.lower_function(ir_fn, ir_program) for ir_fn in ir_program.functions]
        return AsmProgram(
            functions=asm_functions,
            string_literals=ir_program.string_literals,
            type_descriptors=ir_program.type_descriptors,
        )

    def lower_function(self, ir_fn: IRFunction, ir_program: IRProgram) -> AsmFunction:
        """Allocate registers, lower, lay out the frame, and add prologue/epilogue."""
        self.ir_program = ir_program
        self._bounds_check_fail_blocks = []
        self._slot_offsets = {}
        # The IR's slots plus this backend's own; kept here so lowering never modifies the IR.
        self.frame = Frame(ir_fn, ir_program.struct_registry, ir_program.sum_type_registry)
        ir = ir_fn.body

        # Reserve the outgoing area (stack arguments, above any shadow space) before lower_ir needs
        # it. Every function keeps the shadow space, as a panic block may call where the IR doesn't.
        self.frame.reserve_outgoing(max(
            (self.abi.outgoing_bytes(len(instr.args)) for instr in ir if isinstance(instr, IRCall)),
            default=self.abi.shadow_space,
        ))

        self._register_assignment = allocate_registers(
            ir, self.abi.allocatable, list(self.abi.callee_saved_pool), ir_fn.temp_homes, ir_fn.params)
        if self.allocation_log is not None:
            self.allocation_log.append((ir, ir_fn.temp_homes, ir_fn.params, dict(self._register_assignment)))
        used = {as_qword_register(Register(r)).name for r in self._register_assignment.values()}
        self._saved_registers = [r for r in self.abi.callee_saved_registers if r in used]
        selector = InstructionSelector(self, ir_fn)
        instructions = selector.lower_params(ir_fn.params, ir)
        instructions.extend(selector.lower_ir(ir))
        instructions.extend(self._gen_bounds_check_panic_block())  # (they read frame slots too)
        self.frame.layout(save_area=8 * len(self._saved_registers), used=self._referenced_slots(instructions))
        self._slot_offsets = self.frame.offsets
        self._patch_frame_slots(instructions)
        self._register_assignment = {}
        instructions = optimize_asm(instructions)

        # With unwind tables, a directive after each step of the prologue records what it did.
        def unwind(text: str) -> list:
            return [Directive(f".seh_{text}")] if self.abi.unwind_tables else []

        prologue: List[Instruction] = [
            Push(Register('rbp')), *unwind("pushreg %rbp"),
            MovQ(src=Register('rsp'), dst=Register('rbp')), *unwind("setframe %rbp, 0"),
        ]
        for reg in self._saved_registers:
            prologue += [Push(Register(reg)), *unwind(f"pushreg %{reg}")]
        if self.abi.probes_stack and self.frame.size >= STACK_PROBE_FROM:
            # ___chkstk_ms touches each page of the %rax bytes below %rsp; it changes no register.
            prologue += [Mov(src=Imm(self.frame.size), dst=Register('eax')), CallInstr('___chkstk_ms'),
                         SubQ(src=Register('rax'), dst=Register('rsp'))]
        elif self.frame.size >= GUARD_PROBE_FROM:
            # A page at a time, each touched, to where %r11 (free here) says the frame ends.
            probe = ir_program.ids.new_label("stack_probe")
            prologue += [MovQ(src=Register('rsp'), dst=Register('r11')),
                         SubQ(src=Imm(self.frame.size), dst=Register('r11')), Label(probe),
                         SubQ(src=Imm(4096), dst=Register('rsp')), MovQ(src=Imm(0), dst=Memory('rsp', 0)),
                         CmpQ(src=Register('r11'), dst=Register('rsp')), Ja(probe),
                         MovQ(src=Register('r11'), dst=Register('rsp'))]
        elif self.frame.size:
            prologue.append(SubQ(src=Imm(self.frame.size), dst=Register('rsp')))
        if self.frame.size:
            prologue += unwind(f"stackalloc {self.frame.size}")
        prologue += unwind("endprologue")

        return AsmFunction(name=ir_fn.name, instructions=prologue + instructions)

    def _gen_epilogue(self) -> List[Instruction]:
        """Restore saved callee-saved registers (from just below %rbp), then leave/ret. With unwind
        tables the same in the one form the unwinder recognizes: `lea`, `pop`s (%rbp last), `ret`."""
        instructions = []
        if self._saved_registers or self.abi.unwind_tables:
            instructions.append(LeaQFrame(offset=-8 * len(self._saved_registers), dst=Register('rsp')))
        for reg in reversed(self._saved_registers):
            instructions.append(Pop(Register(reg)))
        instructions.append(Pop(Register('rbp')) if self.abi.unwind_tables else Leave())
        instructions.append(Ret())
        return instructions


# Entry points

def lower_to_asm(ir_program: IRProgram, target: Target) -> str:
    """Lower an optimized IRProgram to assembly text."""
    return Emitter(target).emit(CodeGenerator(abi_for(target)).generate(ir_program))
