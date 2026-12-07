"""Statements: a function's body, statement by statement.

StatementChecker checks each function: its parameters, then its statements in order, keeping where
checking is (Context) up to date as blocks open and close and as conditions narrow what is known.
The expressions in them are ExpressionChecker's; nothing there calls back here."""

from typing import Dict, List, Optional

from parser import (
    Assign, Binary, Break, Call, Continue, Defer, ExprStmt, Field, For, ForIn, Function, If, Index, IsCheck, Match,
    Node, Return, Select, Spawn, VarDecl, Variable, While,
)
from scopes import BUILTIN_FUNCTION_NAMES, display_name as shown
from semantic.context import Context
from semantic.errors import SemanticError
from semantic.flow import (
    Scopes, always_ends, always_leaves, always_returns, conditions_after, conjuncts, contains_reachable_break,
)
from semantic.type_resolution import shared_part
from typesys import SCOPE_KINDS, Type, TypeKind


_MAIN_PARAMS = ([], [Type.INT, Type(TypeKind.POINTER, element_type=Type.UINT8)])

# Types the C runtime can read as main's int exit status.
_MAIN_RETURN_TYPES = (Type.INT, Type.INT32, Type.INT8, Type.UINT8, Type.BOOL)


def _check_main_signature(fn, param_types: list, return_type: Type) -> None:
    """`main` is called by the C runtime: it returns the exit status (normally `int`) and takes no
    parameters or `(int argc, *byte argv)`."""
    if return_type not in _MAIN_RETURN_TYPES:
        raise SemanticError(
            f"'main' must return int (the program's exit status), not "
            f"{'nothing' if return_type == Type.VOID else return_type} -- declare it 'def int main()'", fn)
    if param_types not in _MAIN_PARAMS:
        raise SemanticError(
            "'main' takes no parameters, or exactly '(int argc, *byte argv)'", fn.params[0] if fn.params else fn)


def _one_of(types) -> str:
    """`A`, `A or B`, `A, B, or C`."""
    names = [str(t) for t in types]
    if len(names) <= 2:
        return " or ".join(names)
    return ", ".join(names[:-1]) + f", or {names[-1]}"


class StatementChecker:
    """Checks functions, one at a time (analyze_function)."""

    def __init__(self, context: Context, decls, facts, symbols, types, expressions, module_set):
        self.context = context
        self.decls = decls
        self.facts = facts
        self.symbols = symbols
        self.types = types
        self.expressions = expressions
        self.module_set = module_set
        self.loop_depth = 0  # enclosing loop count
        self._assignments: list = []  # decl ids, as variables are assigned on paths that reach what follows

    def _enter(self, decl: Node) -> None:
        """Check `decl` (a top-level declaration, under its key) in its own file's scope."""
        self.context.scope = self.module_set.scope_of[decl.nid]

    def _type(self, type_expr, node: Node, sums: bool = True) -> Type:
        return self.types.resolve(type_expr, node, self.context.scope, sums)

    def _return_type(self, decl) -> Type:
        return self.types.return_type(decl, self.context.scope)

    def analyze_function(self, fn: Function) -> None:
        self._enter(fn)
        self.context.scopes = Scopes(self.symbols, self.decls, self.facts)
        self.context.bindable, self.context.bound = set(), set()
        self._assignments = []  # decl ids, as variables are assigned on paths that reach what follows
        self.loop_depth = 0
        # Params are locals; _declare also catches duplicates.
        for p in fn.params:
            param_type = self._type(p.type, p)
            self.facts.types[p.nid] = param_type
            self.facts.symbols[p.nid] = self.symbols.new(p.name, 'param', param_type, p)
            self.context.scopes.declare(p.name, param_type, p, self.facts.symbols[p.nid].id)
        return_type = self._return_type(fn)
        self.facts.returns[fn.nid] = return_type
        self._analyze_block(fn.body, return_type)
        if return_type == Type.NEVER and not always_ends(fn.body, self.facts.types, ()):
            raise SemanticError(
                f"Function '{shown(fn.name)}' is declared never, but can finish -- every path must end in a call "
                f"to a never function (such as panic) or in a `while true` it doesn't break out of", fn)
        # Void functions may fall off the end.
        if return_type not in (Type.VOID, Type.NEVER) and not always_returns(fn.body, self.facts.types):
            raise SemanticError(
                f"Function '{shown(fn.name)}' (declared to return {return_type}) "
                f"does not return a value on all code paths",
                fn,
            )
        if fn.name == 'main':  # (after its body: what is wrong in there is said first)
            _check_main_signature(fn, *self.decls.functions['main'])

    def _analyze_block(self, statements: List[Node], return_type: Type) -> None:
        """Check a block's statements in the current scope. What an `if` or a `while` establishes for
        the code after it narrows the rest of the block; what a statement assigns is forgotten."""
        mark = self.context.scopes.mark()
        for stmt in statements:
            first = len(self._assignments)
            self.analyze_statement(stmt, return_type)
            assigned = set(self._assignments[first:])  # here, or in nested blocks that reach what follows
            if isinstance(stmt, If):
                known_false, known_true = conditions_after(stmt, self.facts.types)
                for condition in known_false:
                    self.context.scopes.apply(self.context.scopes.when(condition)[1])
                if known_true is not None:
                    self.context.scopes.apply(self.context.scopes.when(known_true)[0])
            for decl_id in assigned:
                self.context.scopes.forget(decl_id)
            if isinstance(stmt, While) and not contains_reachable_break(stmt.body):
                # The loop ended because its condition was false.
                self.context.scopes.apply(self.context.scopes.when(stmt.condition)[1])
        self.context.scopes.end_region(mark)

    def _analyze_body(self, statements: List[Node], return_type: Type, known: Optional[dict] = None) -> None:
        """A block in a scope of its own, narrowed by `known` (one of _when's results)."""
        mark, first = self.context.scopes.mark(), len(self._assignments)
        self.context.scopes.push()
        self.context.scopes.apply(known)
        self._analyze_block(statements, return_type)
        self.context.scopes.pop()
        self.context.scopes.end_region(mark)
        if always_leaves(statements, self.facts.types):
            del self._assignments[first:]  # what follows the enclosing statement isn't reached from here

    def analyze_statement(self, stmt: Node, return_type: Type) -> None:
        if isinstance(stmt, VarDecl):
            self.analyze_var_decl(stmt)
        elif isinstance(stmt, Assign):
            self.analyze_assign(stmt)
        elif isinstance(stmt, Return):
            self.analyze_return(stmt, return_type)
        elif isinstance(stmt, If):
            self.analyze_if(stmt, return_type)
        elif isinstance(stmt, Match):
            self.analyze_match(stmt, return_type)
        elif isinstance(stmt, While):
            self.analyze_while(stmt, return_type)
        elif isinstance(stmt, For):
            self.analyze_for(stmt, return_type)
        elif isinstance(stmt, ForIn):
            self.analyze_for_in(stmt, return_type)
        elif isinstance(stmt, Defer):
            self.analyze_defer(stmt)
        elif isinstance(stmt, Spawn):
            self.analyze_spawn(stmt, None)
        elif isinstance(stmt, Select):
            self.analyze_select(stmt, return_type)
        elif isinstance(stmt, Break):
            self.analyze_break(stmt)
        elif isinstance(stmt, Continue):
            self.analyze_continue(stmt)
        elif isinstance(stmt, ExprStmt):
            if self.expressions.check_expr_allowing_struct_literal(stmt.expr) not in (Type.VOID, Type.NEVER):
                raise SemanticError(
                    f"{self._what_gives(stmt.expr)} gives a value ({self.facts.types[stmt.expr.nid]}) that nothing "
                    f"uses -- use it, or throw it away with `_ = ...`", stmt.expr)
        else:
            raise SemanticError(f"No semantic rule for statement: {stmt!r}", stmt)

    def analyze_var_decl(self, stmt: VarDecl) -> None:
        declared_type = self._type(stmt.var_type, stmt)
        if declared_type.kind in SCOPE_KINDS or isinstance(stmt.init, Spawn):
            return self._declare_scope_variable(stmt, declared_type)
        missing = self.expressions.without_zero_value(declared_type) if stmt.init is None else None
        if missing is not None:
            # Only a sum with a `none` variant has a zero value (that variant).
            what = f"{missing} has" if missing == declared_type else f"{declared_type} contains {missing}, which has"
            raise SemanticError(
                f"'{stmt.name}' (declared {declared_type}) has no initializer -- {what} no zero value, "
                f"so one is required here (a sum type's zero value is its `none` variant, if it has one)",
                stmt,
            )
        if stmt.init is not None:
            # Checked before declaring, so `int a = a` fails.
            init_type = self.expressions.check_value_flowing_into_allowing_struct_literal(stmt.init, declared_type)
            if not self.expressions.types_compatible(init_type, declared_type):
                raise SemanticError(
                    f"Cannot initialize '{stmt.name}' (declared {declared_type}) "
                    f"with a value of type {init_type}"
                    + self.expressions.sum_gap(init_type, declared_type, stmt.init),
                    stmt,
                )
        self.facts.types[stmt.nid] = declared_type
        self.facts.symbols[stmt.nid] = self.symbols.new(stmt.name, 'local', declared_type, stmt)
        self.context.scopes.declare(stmt.name, declared_type, stmt, self.facts.symbols[stmt.nid].id)

    def _declare_scope_variable(self, stmt: VarDecl, declared_type: Type) -> None:
        """A task, declared with the spawn it is the task of; or a group, declared empty."""
        if declared_type.kind == TypeKind.GROUP:
            if stmt.init is not None:
                raise SemanticError(
                    f"A group is declared empty, as in `{declared_type} {stmt.name}`, and tasks are spawned into it "
                    f"(`spawn f() in {stmt.name}`) -- it takes no initializer", stmt.init)
        elif declared_type.kind != TypeKind.TASK:
            raise SemanticError(
                f"A spawn gives a task, which '{stmt.name}' (declared {declared_type}) can't hold -- declare it "
                f"as a task, as in `task[int] {stmt.name} = spawn f()`", stmt.init)
        elif not isinstance(stmt.init, Spawn):
            raise SemanticError(
                f"A task is declared with the spawn it is the task of, as in `{declared_type} {stmt.name} = "
                f"spawn f()`", stmt.init or stmt)
        elif stmt.init.group is not None:
            raise SemanticError(
                "A task spawned into a group is the group's, so it is spawned as a statement of its own: "
                "`spawn f() in g`", stmt.init)
        else:
            self.analyze_spawn(stmt.init, declared_type)
        self.facts.types[stmt.nid] = declared_type
        self.facts.symbols[stmt.nid] = self.symbols.new(stmt.name, 'local', declared_type, stmt)
        self.context.scopes.declare(stmt.name, declared_type, stmt, self.facts.symbols[stmt.nid].id)

    def analyze_spawn(self, stmt: Spawn, declared: Optional[Type]) -> None:
        """`spawn CALL [in g]`, or the spawn a task `declared` (its type) is initialized with. The call is of
        one of the program's own functions or methods (as `defer`'s, its receiver and arguments are
        evaluated here); not of a builtin, an extern, or a method with a pointer receiver, which would
        reach the spawner's memory. What it gives must be what the task or group is of: nothing, for one
        without a result type, or for a spawn that keeps no task."""
        call = stmt.call
        name = self.expressions.calls.callee(call)  # (None for a method)
        if self.expressions.calls.struct_literal(call) is not None or name in self.decls.enums:
            raise SemanticError(f"'spawn' takes a call to a function or a method; `{shown(call.name)}(...)` "
                                f"makes a value", call)
        if name in BUILTIN_FUNCTION_NAMES or name in self.decls.intrinsic_original_names \
                or name in self.decls.extern_names:
            what = "an extern" if name in self.decls.extern_names else "a builtin"
            raise SemanticError(
                f"'{shown(name)}' is {what}: only the program's own functions and methods can be spawned", call)
        result = self.expressions.check_expr(call)  # (an undeclared function is reported here)
        if name is None:  # a method: its key, and whether its receiver is a pointer
            name = self.facts.calls[call.nid][0]
            owner, method = name.rsplit('.', 1)
            if (owner, method) in self.decls.pointer_receivers:
                raise SemanticError(
                    f"Method '{method}' of '{shown(owner)}' has a pointer receiver, so it can't be spawned: "
                    f"the task would share the receiver with its spawner", call)
        if stmt.group is not None:
            if isinstance(stmt.group, Variable):
                self.context.handed.add(stmt.group.nid)
            group_type = self.expressions.check_expr(stmt.group)
            if group_type.kind != TypeKind.GROUP:
                raise SemanticError(f"'spawn ... in' takes a group to spawn into, got {group_type}", stmt.group)
            declared = group_type
        self._check_spawned_parameters(name, call)
        wanted = declared.element_type if declared is not None else None
        gives = None if result in (Type.VOID, Type.NEVER) else result
        if gives == wanted:
            return
        if declared is None:
            raise SemanticError(
                f"'{shown(call.name)}' gives a value ({result}) that nothing would use -- keep its task "
                f"(`task[{result}] t = spawn ...`) to wait for it, or spawn it into a group[{result}]", call)
        if gives is None:
            raise SemanticError(
                f"'{shown(call.name)}' gives nothing, so it is spawned as a {declared.kind.name.lower()} without a "
                f"result type, not a {declared}", call)
        raise SemanticError(
            f"'{shown(call.name)}' gives {result}, so it is spawned as a "
            f"{declared.kind.name.lower()}[{result}], not a {declared}", call)

    def _check_spawned_parameters(self, name: str, call: Call) -> None:
        """A task's arguments are copied to it, and so far they may hold nothing that points into memory
        (no slice, dict, or pointer, in any part): what a task has is its own."""
        param_types = self.decls.functions[name][0]
        method = call.receiver is not None
        params = ['the receiver'] * method + [f"parameter {i}" for i in range(1, len(param_types) + 1 - method)]
        for what, param_type in zip(params, param_types):
            shared = shared_part(param_type, self.decls.structs, self.decls.sum_types)
            if shared is not None:
                holds = f"a {param_type}" if shared == param_type else f"{param_type}, which holds a {shared}"
                raise SemanticError(
                    f"Can't spawn '{shown(call.name)}': its {what} is {holds}, and would share memory with the "
                    f"spawner -- a task's arguments can't hold a slice, dict, or pointer yet", call)

    def _what_gives(self, expr: Node) -> str:
        """Checked `expr` as the subject of a sentence about its value: a call by what it calls."""
        if self.expressions.calls.struct_literal(expr) is not None:
            return "This struct literal"
        if isinstance(expr, Call):
            return f"This call to {'method ' if expr.receiver is not None else ''}'{expr.name}'"
        return "This expression"

    def analyze_assign(self, stmt: Assign) -> None:
        """`target = value` or `target op= value`, to a name, field, element, or pointee; `_ = value`
        evaluates the value and throws it away."""
        target = stmt.target
        if isinstance(stmt.value, Spawn):
            raise SemanticError("A spawn gives a task, which is declared with it, as in `task t = spawn f()` -- a "
                                "task can't be assigned", stmt.value)
        if isinstance(target, Variable) and target.name == '_':
            if stmt.op is not None:
                raise SemanticError(f"`_ {stmt.op.symbol()}= ...` has nothing to work on: `_ = value` only throws a "
                                    f"value away", stmt)
            if self.expressions.check_expr_allowing_struct_literal(stmt.value) in (Type.VOID, Type.NEVER):
                raise SemanticError(f"{self._what_gives(stmt.value)} gives no value to throw away", stmt.value)
            return
        if isinstance(target, Variable):
            if self.expressions.const_key(target.name) is not None and not self.context.scopes.is_local(target.name):
                raise SemanticError(f"Cannot assign to constant '{target.name}'", stmt)
            _, decl_id = self.expressions.resolve(target.name, stmt)
            self.facts.decls[target.nid] = decl_id
            target_type = self.symbols[decl_id].type if decl_id is not None \
                else self.expressions.lookup(target.name, stmt)
            what = f"to '{target.name}' (declared {target_type})"
            if target_type.kind in SCOPE_KINDS:
                kind = target_type.kind.name.lower()
                raise SemanticError(
                    f"'{target.name}' is a {kind} ({target_type}), which can't be assigned: a {kind} is the one it "
                    f"was declared as", stmt)
        elif isinstance(target, Index):
            target_type = self.expressions.check_indexable_and_index(target.array, target.index)
            what = f"to an array element of type {target_type}"
        elif isinstance(target, Field):
            if target.nid in self.module_set.qualified:
                raise SemanticError(f"Cannot assign to constant '{target.name}'", stmt)
            target_type = self.expressions.check_struct_and_field(target.base, target.name)
            what = f"to field '{target.name}' of type {target_type}"
        else:
            pointer_type = self.expressions.check_expr(target.operand)
            if pointer_type.kind != TypeKind.POINTER:
                raise SemanticError(
                    f"Cannot dereference a value of type {pointer_type} for assignment -- '*' requires a pointer "
                    f"operand",
                    target.operand,
                )
            target_type = pointer_type.element_type
            what = f"through a pointer to {target_type}"
        self.facts.types[target.nid] = target_type
        if stmt.op is not None:
            # Checked as the operation it performs: `target op value`.
            operation = Binary(op=stmt.op, left=target, right=stmt.value, line=stmt.line, col=stmt.col, file=stmt.file)
            self.expressions.check_binary(operation)
            return
        value_type = self.expressions.check_value_flowing_into_allowing_struct_literal(stmt.value, target_type)
        if not self.expressions.types_compatible(value_type, target_type):
            gap = self.expressions.sum_gap(value_type, target_type, stmt.value)
            raise SemanticError(f"Cannot assign a value of type {value_type} {what}{gap}", stmt)
        if isinstance(target, Variable) and self.facts.decls[target.nid] is not None:
            self._assignments.append(self.facts.decls[target.nid])  # the value was read as narrowed; no longer
            self.context.scopes.forget(self.facts.decls[target.nid])

    def analyze_return(self, stmt: Return, return_type: Type) -> None:
        """`return [expr]`; bare return only in void functions."""
        if return_type == Type.NEVER:
            raise SemanticError("Function is declared never, so it can't return", stmt)
        if stmt.value is None:
            if return_type != Type.VOID:
                raise SemanticError(
                    f"Function is declared to return {return_type}, but "
                    f"this bare 'return' returns nothing",
                    stmt,
                )
            return
        value_type = self.expressions.check_value_flowing_into_allowing_struct_literal(stmt.value, return_type)
        if return_type == Type.VOID:
            raise SemanticError(
                f"Function has no declared return type and cannot "
                f"return a value (got {value_type}) -- use a bare "
                f"'return' instead",
                stmt,
            )
        if not self.expressions.types_compatible(value_type, return_type):
            raise SemanticError(
                f"Function is declared to return {return_type}, but this "
                f"'return' statement returns {value_type}"
                + self.expressions.sum_gap(value_type, return_type, stmt.value),
                stmt,
            )

    def analyze_if(self, stmt: If, return_type: Type) -> None:
        # `EXPR is T as NAME` binds NAME when it is the condition, or one of the checks its `and`s join
        # (check_is_check declares it, in evaluation order). A scope of their own holds the names.
        binders = [c for c in conjuncts(stmt.condition) if isinstance(c, IsCheck) and c.binds]
        whole = isinstance(stmt.condition, IsCheck) and stmt.condition.binds
        if binders:
            self.context.scopes.push()
            self.context.bindable.update(c.nid for c in binders)

        condition_type = self.expressions.check_expr(stmt.condition)
        if condition_type != Type.BOOL:
            raise SemanticError(
                f"'if' condition must be bool, got {condition_type} "
                f"(no implicit int-to-bool conversion -- try `x != 0` "
                f"instead of `x`)",
                stmt.condition,
            )

        # What the condition says when true narrows then_body, and what it says when false narrows
        # else_body (and what follows the `if`, when its other branches always leave: _analyze_block).
        when_true, when_false = self.context.scopes.when(stmt.condition)
        self._analyze_body(stmt.then_body, return_type, when_true)
        if binders and not whole:
            self.context.scopes.pop()  # in the `else`, a check after an `and` may never have run: its name is unset
        if stmt.else_body is not None:
            self._analyze_body(stmt.else_body, return_type, when_false)
        if whole:
            self.context.scopes.pop()

    def analyze_select(self, stmt: Select, return_type: Type) -> None:
        """Each arm's channel (and a send's value) is evaluated, in order, before any arm is taken; an arm's
        `recv(c) as NAME` binds what is received (a value, or `closed`) for its body."""
        received = []
        for arm in stmt.arms:
            chan_type = self.expressions.calls.channel(arm.channel, arm.kind)
            if arm.kind == 'send':
                self.expressions.calls.check_sent(arm.value, chan_type)
            if arm.kind == 'recv':
                self.facts.types[arm.nid] = self.expressions.calls.receive_type(chan_type, arm)
            received.append(self.facts.types.get(arm.nid))
        for arm, received_type in zip(stmt.arms, received):
            self.context.scopes.push()
            if arm.binding is not None:
                self.facts.symbols[arm.nid] = self.symbols.new(arm.binding, 'local', received_type, arm)
                self.context.scopes.declare(arm.binding, received_type, arm, self.facts.symbols[arm.nid].id)
            self._analyze_body(arm.body, return_type)
            self.context.scopes.pop()
        if stmt.else_body is not None:
            self._analyze_body(stmt.else_body, return_type)

    def analyze_match(self, stmt: 'Match', return_type: Type) -> None:
        """Each arm narrows the subject within its own body, like `if NAME is T:` (the order of checks,
        and so of errors, is that of the equivalent `if`/`else` chain)."""
        first_check = stmt.arms[0][0]
        has_binding = stmt.subject is not None
        if has_binding:
            self.context.scopes.push()
            self.expressions.declare_is_binding(first_check)
        self.expressions.check_expr(first_check)
        if first_check.nid in self.facts.enum_checks:
            self._analyze_enum_match(stmt, return_type)
            if has_binding:
                self.context.scopes.pop()
            return
        tested = set()
        decl_id = self.facts.decls[first_check.nid]
        for i, (check, body) in enumerate(stmt.arms):
            self.expressions.check_expr(check)
            if i == 0:
                self._check_match_exhaustiveness(stmt)
            # An arm is reached only if none before it was: it has what it tests for, less what they did.
            arm = self._variants_tested(self.facts.narrowed[check.nid]) - tested
            self._analyze_body(body, return_type, {decl_id: (stmt.variable_name, frozenset(arm))})
            tested |= arm
        if stmt.else_body is not None:  # the subject is none of the arms' variants
            self._analyze_body(stmt.else_body, return_type,
                               {decl_id: (stmt.variable_name, self.context.scopes.possible_variants(decl_id) - tested)})
        if has_binding:
            self.context.scopes.pop()

    def _analyze_enum_match(self, stmt: 'Match', return_type: Type) -> None:
        """`match` on an enum: each arm names a member, and the arms cover every member unless there is
        an `else`. Nothing is narrowed."""
        subject_type = self.facts.enum_checks[stmt.arms[0][0].nid][1]
        members = self.decls.enums[subject_type.enum_name].members
        seen = set()
        for check, _ in stmt.arms:
            self.expressions.check_expr(check)
            if check.nid not in self.facts.enum_checks:
                raise SemanticError(f"'{check.type_name}' is not a member of {subject_type}", check)
            index = self.facts.enum_checks[check.nid][0]
            if index in seen:
                raise SemanticError(
                    f"'{members[index]}' is tested more than once in this match on '{stmt.variable_name}'", check)
            seen.add(index)
        missing = [member for index, member in enumerate(members) if index not in seen]
        if missing and stmt.else_body is None:
            raise SemanticError(
                f"This match on '{stmt.variable_name}' (declared {subject_type}) doesn't cover every member -- "
                f"missing: {', '.join(missing)} (add an arm for each, or an 'else:' to cover the rest)", stmt)
        for _, body in stmt.arms:
            self._analyze_body(body, return_type)
        if stmt.else_body is not None:
            self._analyze_body(stmt.else_body, return_type)

    def _variants_tested(self, tested: Type) -> set:
        """The variants an `is` check for `tested` is true of: itself, or each of a sum's."""
        if tested.kind == TypeKind.SUM:
            return set(self.decls.sum_types[tested.sum_type_name].variants)
        return {tested}

    def _check_match_exhaustiveness(self, stmt: 'Match') -> None:
        """Reject an arm that can't be reached; without an else, require an arm for every variant the
        subject can hold here: all its type's, less any that earlier checks have ruled out."""
        subject_name = stmt.variable_name
        decl_id = self.facts.decls[stmt.arms[0][0].nid]
        subject_type = self.symbols[decl_id].type  # as declared
        declared = self.decls.sum_types[subject_type.sum_type_name].variants
        # (Where it can hold nothing at all, in code no path reaches, there is nothing to go by.)
        possible = set(self.context.scopes.possible_variants(decl_id)) or set(declared)
        narrowed = len(possible) < len(declared)

        seen: Dict[Type, IsCheck] = {}
        covered: set = set()  # the variants the arms so far take between them
        for arm_condition, _ in stmt.arms:
            arm_type = self._type(arm_condition.type_name, arm_condition)
            if arm_type in seen:
                raise SemanticError(
                    f"'{arm_condition.type_name}' is tested more than once in "
                    f"this match on '{subject_name}'",
                    arm_condition,
                )
            tested = self._variants_tested(arm_type) & set(declared)  # (what isn't a variant is the check's to say)
            if tested and not tested & possible:
                raise SemanticError(
                    f"'{arm_condition.type_name}' is never reached in this match on '{subject_name}': checks "
                    f"before the match have ruled it out, so '{subject_name}' can only be "
                    f"{_one_of(v for v in declared if v in possible)} here", arm_condition)
            if tested and tested & possible <= covered:
                raise SemanticError(
                    f"'{arm_condition.type_name}' is never reached in this match on '{subject_name}': the arms "
                    f"above it take every variant it tests for", arm_condition)
            seen[arm_type] = arm_condition
            covered |= tested

        if stmt.else_body is not None:
            return

        missing = [v for v in declared if v in possible and v not in covered]
        if missing:
            raise SemanticError(
                f"This match on '{subject_name}' (declared {subject_type}) "
                f"doesn't cover every variant{' it can hold here' if narrowed else ''} -- missing: "
                f"{', '.join(str(v) for v in missing)} "
                f"(add an arm for each, or an 'else:' to cover the rest)",
                stmt,
            )

    def analyze_defer(self, stmt: Defer) -> None:
        """`defer CALL`: the call is checked here, as what it is here (its receiver and arguments are
        evaluated here, so what `is` checks have shown of them is what holds); it must be one that
        returns, and a call of something, not a struct literal."""
        if self.expressions.calls.struct_literal(stmt.call) is not None:
            raise SemanticError(
                f"'defer' takes a call to a function or a method; `{shown(stmt.call.name)}(...)` makes a value",
                stmt.call)
        if self.expressions.check_expr(stmt.call) == Type.NEVER:
            raise SemanticError(
                f"'{shown(stmt.call.name)}' never returns, so it can't be deferred: leaving the block would end "
                f"the program", stmt.call)

    def analyze_while(self, stmt: While, return_type: Type) -> None:
        """The condition narrows the body, like an `if`'s (and, when it is false, what follows a loop
        with no `break`: _analyze_block)."""
        self.context.scopes.forget_assigned_in(stmt.body)
        condition_type = self.expressions.check_expr(stmt.condition)
        if condition_type != Type.BOOL:
            raise SemanticError(
                f"'while' condition must be bool, got {condition_type} "
                f"(no implicit int-to-bool conversion -- try `x != 0` "
                f"instead of `x`)",
                stmt.condition,
            )

        self.loop_depth += 1
        self._analyze_body(stmt.body, return_type, self.context.scopes.when(stmt.condition)[0])
        self.loop_depth -= 1

    def analyze_for(self, stmt: For, return_type: Type) -> None:
        """`for init; cond; increment:`; one scope spans all clauses."""
        self.context.scopes.push()
        if isinstance(stmt.init, VarDecl) and self._type(stmt.init.var_type, stmt.init).kind in SCOPE_KINDS:
            raise SemanticError("A for-loop's init clause can't declare a task or a group: declare it before the "
                                "loop, or in its body", stmt.init)
        self.analyze_statement(stmt.init, return_type)
        self.context.scopes.forget_assigned_in([stmt.body, stmt.increment])
        condition_type = self.expressions.check_expr(stmt.condition)
        if condition_type != Type.BOOL:
            raise SemanticError(
                f"'for' condition must be bool, got {condition_type} "
                f"(no implicit int-to-bool conversion -- try `x != 0` "
                f"instead of `x`)",
                stmt.condition,
            )
        self.loop_depth += 1
        mark = self.context.scopes.mark()
        # The condition narrows the body, as a `while`'s does.
        self.context.scopes.apply(self.context.scopes.when(stmt.condition)[0])
        self._analyze_block(stmt.body, return_type)
        self.context.scopes.end_region(mark)
        self.loop_depth -= 1
        self.analyze_statement(stmt.increment, return_type)
        self.context.scopes.pop()

    def analyze_for_in(self, stmt: ForIn, return_type: Type) -> None:
        """`for a[, b] in iterable:` over an array, slice, dict, or string (its bytes), which any
        expression may give: it is evaluated once, before the first time round. Or `for a in Enum:`, over
        an enum's members."""
        enum = self.expressions.enum_named_by(stmt.iterable)
        if enum is not None:
            return self._analyze_for_members(stmt, Type(TypeKind.ENUM, enum_name=enum), return_type)
        iterable_type = self.expressions.check_expr(stmt.iterable)
        if iterable_type.kind == TypeKind.ENUM:
            raise SemanticError(
                f"'for ... in' goes through an enum's members when it is given the enum itself, as in "
                f"`for {stmt.binding_names[-1]} in {iterable_type}:`; this is one {iterable_type} value",
                stmt.iterable)
        if iterable_type.kind not in (TypeKind.ARRAY, TypeKind.SLICE, TypeKind.DICT, TypeKind.STR, TypeKind.CHAN):
            raise SemanticError(
                f"'for ... in' requires an array, slice, dict, str, or channel as its own "
                f"iterable (or an enum, for its members), got {iterable_type}",
                stmt.iterable,
            )
        num_bindings = len(stmt.binding_names)
        if iterable_type.kind == TypeKind.CHAN and num_bindings != 1:
            raise SemanticError(
                f"'for ... in' over a channel takes one name, for each value received until it is closed", stmt)
        if iterable_type.kind == TypeKind.CHAN:
            self.expressions.calls.receive_type(iterable_type, stmt)  # (what it can't receive, it can't loop over)
            binding_types = [iterable_type.element_type]
        elif iterable_type.kind == TypeKind.STR:
            binding_types = [Type.INT, Type.UINT8] if num_bindings == 2 else [Type.UINT8]
        elif iterable_type.kind == TypeKind.DICT:
            binding_types = [iterable_type.key_type, iterable_type.element_type][:num_bindings]
        else:
            binding_types = [
                Type.INT, iterable_type.element_type] if num_bindings == 2 else [iterable_type.element_type]
        self.context.scopes.push()
        symbols = [
            self.symbols.new(name, 'binding', t, stmt) for name, t in zip(stmt.binding_names, binding_types)
        ]
        self.facts.for_symbols[stmt.nid] = symbols
        for name, binding_type, sym in zip(stmt.binding_names, binding_types, symbols):
            if name != '_':  # (`for i, _ in xs`: what would be bound is thrown away)
                self.context.scopes.declare(name, binding_type, stmt, sym.id)
        self.context.scopes.forget_assigned_in(stmt.body)
        self.loop_depth += 1
        self._analyze_block(stmt.body, return_type)
        self.loop_depth -= 1
        self.context.scopes.pop()

    def _analyze_for_members(self, stmt: ForIn, enum: Type, return_type: Type) -> None:
        """`for member in Enum:`: the body once for each member, in the order they are declared."""
        if len(stmt.binding_names) != 1:
            raise SemanticError(
                f"'for ... in' over an enum takes one name, for each member in turn; a member's position is "
                f"`int({stmt.binding_names[-1]})`", stmt)
        self.context.scopes.push()
        symbol = self.symbols.new(stmt.binding_names[0], 'binding', enum, stmt)
        self.facts.for_symbols[stmt.nid] = [symbol]
        self.facts.member_loops[stmt.nid] = enum
        self.context.scopes.declare(stmt.binding_names[0], enum, stmt, symbol.id)
        self.context.scopes.forget_assigned_in(stmt.body)
        self.loop_depth += 1
        self._analyze_block(stmt.body, return_type)
        self.loop_depth -= 1
        self.context.scopes.pop()

    def analyze_break(self, stmt: Break) -> None:
        if self.loop_depth == 0:
            raise SemanticError("'break' outside of a loop", stmt)

    def analyze_continue(self, stmt: Continue) -> None:
        if self.loop_depth == 0:
            raise SemanticError("'continue' outside of a loop", stmt)
