from __future__ import annotations
from typing import Sequence, Iterable, Mapping, Tuple
from enum import Enum
from qiskit.circuit import Gate, ControlledGate, QuantumCircuit, Register, QuantumRegister, Bit
from qiskit.circuit.classical import expr
from qiskit.circuit.parameterexpression import ParameterValueType
from qiskit.circuit.operation import Operation
from qiskit._accelerate.circuit import CircuitInstruction
from qiskit.circuit.instructionset import InstructionSet
from qiskit.circuit.quantumcircuit import QubitSpecifier
from qiskit.circuit.quantumcircuit import ClbitSpecifier
from qiskit.circuit.exceptions import CircuitError
from qiskit.quantum_info import Statevector
import numpy as np
import quaternion
from numpy import quaternion

class Linearity(Enum):
    RIGHT = 1
    LEFT = 2
    RIGHT_AND_LEFT = 3

class QuatGate(Gate):
    def __init__(
        self,
        name: str,
        num_qubits: int,
        params: list,
        label: str | None = None,
        left_linear: bool = False,
    ):
        super().__init__(name, num_qubits + 1, params, label)
        self.left_linear = left_linear

    def control(
        self,
        num_ctrl_qubits: int = 1,
        label: str | None = None,
        ctrl_state: int | str | None = None,
        annotated: bool | None = None,
    ):
        if not annotated:
            cgate = super().control(num_ctrl_qubits, label, ctrl_state, annotated)
            return ControlledQuatGate(
                cgate.name,
                cgate.num_qubits - 1,
                cgate.params,
                cgate.label,
                self.left_linear,
                cgate.num_ctrl_qubits,
                cgate.definition,
                cgate.ctrl_state,
                base_gate=self
            )
        else:
            return super().control(num_ctrl_qubits, label, ctrl_state, annotated)

    def inverse(self):
        gate = super().inverse()
        inverse_gate = QuatGate(name=gate.name, num_qubits=self.num_quat_qubits, params=gate.params.copy(), left_linear=self.left_linear)
        inverse_gate.definition = gate.definition

        return inverse_gate
    
    def reverse_quat_ops(self):
        if not isinstance(self.definition, QuatQuantumCircuit):
            return self.copy()

        reverse_inst = self.copy(name=self.name + "_reverse")
        reversed_definition = self.definition.copy_empty_like()
        for inst in reversed(self.definition):
            operation = inst.operation
            if isinstance(operation, QuatGate):
                operation = operation.reverse_quat_ops()
            reversed_definition._append(operation, inst.qubits, inst.clbits)
        
        reverse_inst.definition = reversed_definition
        return reverse_inst

    @property
    def num_quat_qubits(self) -> int:
        return self.num_qubits - 1

class ControlledQuatGate(QuatGate, ControlledGate):
    def __init__(
        self,
        name: str,
        num_qubits: int,
        params: list,
        label: str | None = None,
        left_linear: bool = False,
        num_ctrl_qubits: int | None = 1,
        definition: QuantumCircuit | None = None,
        ctrl_state: int | str | None = None,
        base_gate: QuatGate | None = None,
        *,
        _base_label=None,
    ):
        ControlledGate.__init__(
            self,
            name,
            num_qubits + 1,
            params,
            label,
            num_ctrl_qubits,
            definition,
            ctrl_state,
            base_gate,
            _base_label=_base_label
        )
        self.left_linear = left_linear

class QuatXGate(QuatGate):
    def __init__(self, label: str | None = None, left_linear: bool = False):
        super().__init__("x_quat", 1, [], label=label, left_linear=left_linear)

    def _define(self):
        qc = QuantumCircuit(2, name=self.name)
        qc.x(0)
        self.definition = qc

class QuatYGate(QuatGate):
    def __init__(self, label: str | None = None, left_linear: bool = False):
        super().__init__("y_quat", 1, [], label=label, left_linear=left_linear)

    def _define(self):
        qc = QuantumCircuit(2, name=self.name)
        qc.y(0)
        if self.left_linear:
            qc.x(1)
            qc.z(1)
            qc.x(1)
        else:
            qc.z(1)
        self.definition = qc

class QuatZGate(QuatGate):
    def __init__(self, label: str | None = None, left_linear: bool = False):
        super().__init__("z_quat", 1, [], label=label, left_linear=left_linear)

    def _define(self):
        qc = QuantumCircuit(2, name=self.name)
        qc.z(0)
        self.definition = qc

class QuatWGate(QuatGate):
    def __init__(self, label: str | None = None, left_linear: bool = False):
        super().__init__("w_quat", 1, [], label=label, left_linear=left_linear)

    def _define(self):
        qc = QuantumCircuit(2, name=self.name)
        qc.z(0)
        qc.x(0)
        qc.x(1)
        qc.z(1)
        self.definition = qc

class QuatVGate(QuatGate):
    def __init__(self, label: str | None = None, left_linear: bool = False):
        super().__init__("v_quat", 1, [], label=label, left_linear=left_linear)

    def _define(self):
        qc = QuantumCircuit(2, name=self.name)
        qc.z(0)
        qc.x(0)
        if self.left_linear:
            qc.y(1)
            qc.z(1)
        else:
            qc.z(1)
            qc.y(1)
        self.definition = qc

class QuatHGate(QuatGate):
    def __init__(self, label: str | None = None, left_linear: bool = False):
        super().__init__("h_quat", 1, [], label=label, left_linear=left_linear)

    def _define(self):
        qc = QuantumCircuit(2, name=self.name)
        qc.h(0)
        self.definition = qc

class QuatRYGate(QuatGate):
    def __init__(self, theta: ParameterValueType, label: str | None = None, left_linear: bool = False):
        super().__init__("ry_quat", 1, [theta], label=label, left_linear=left_linear)

    def _define(self):
        qc = QuantumCircuit(2, name=self.name)
        theta = self.params[0]
        if self.left_linear:
            qc.ry(-theta, 0)
        else:
            qc.ry(theta, 0)
        self.definition = qc

class QuatSGate(QuatGate):
    def __init__(self, label: str | None = None, left_linear: bool = False):
        super().__init__("s_quat", 1, [], label=label, left_linear=left_linear)

    def _define(self):
        qc = QuantumCircuit(2, name=self.name)
        qc.s(0)
        qc.z(1)
        self.definition = qc

class QuatSjGate(QuatGate):
    def __init__(self, label: str | None = None, left_linear: bool = False):
        super().__init__("sj_quat", 1, [], label=label, left_linear=left_linear)

    def _define(self):
        qc = QuantumCircuit(2, name=self.name)
        if self.left_linear:
            qc.cz(0, 1)
            qc.cx(0, 1)
        else:
            qc.cx(0, 1)
            qc.cz(0, 1)
        self.definition = qc

class QuatSkGate(QuatGate):
    def __init__(self, label: str | None = None, left_linear: bool = False):
        super().__init__("sk_quat", 1, [], label=label, left_linear=left_linear)

    def _define(self):
        qc = QuantumCircuit(2, name=self.name)
        qc.cz(0, 1)
        qc.cy(0, 1)
        self.definition = qc

class QuatSdgGate(QuatGate):
    def __init__(self, label: str | None = None, left_linear: bool = False):
        super().__init__("sdg_quat", 1, [], label=label, left_linear=left_linear)

    def _define(self):
        qc = QuantumCircuit(2, name=self.name)
        qc.sdg(0)
        qc.z(1)
        self.definition = qc

class QuatSjdgGate(QuatGate):
    def __init__(self, label: str | None = None, left_linear: bool = False):
        super().__init__("sjdg_quat", 1, [], label=label, left_linear=left_linear)

    def _define(self):
        qc = QuantumCircuit(2, name=self.name)
        if self.left_linear:
            qc.cx(0, 1)
            qc.cz(0, 1)
        else:
            qc.cz(0, 1)
            qc.cx(0, 1)
        self.definition = qc

class QuatSkdgGate(QuatGate):
    def __init__(self, label: str | None = None, left_linear: bool = False):
        super().__init__("skdg_quat", 1, [], label=label, left_linear=left_linear)

    def _define(self):
        qc = QuantumCircuit(2, name=self.name)
        qc.cy(0, 1)
        qc.cz(0, 1)
        self.definition = qc

class QuatPhaseGate(QuatGate):
    def __init__(self, q: quaternion, label: str | None = None, left_linear: bool = False):
        if not q.nonzero() or q.isinf() or q.isnan():
            raise CircuitError("Quaternion cannot be zero or contain INF or NAN components.")
        super().__init__("p_quat", 1, [q.w, q.x, q.y, q.z], label=label, left_linear=left_linear)

    def _define(self):
        q = quaternion(*self.params)
        theta = np.acos((q.w**2 + q.x**2 - q.y**2 - q.z**2)/q.norm())
        gamma = np.atan2(q.x, q.w)
        phi = np.atan2(q.z, q.y)
        qc = QuantumCircuit(2, name=self.name)
        if self.left_linear:
            qc.cu(theta, phi - gamma, -phi - gamma, gamma, 0, 1)
        else:
            qc.cu(-theta, -phi - gamma, phi - gamma, gamma, 0, 1)
        self.definition = qc

class QuatSwapGate(QuatGate):
    def __init__(self, label: str | None = None, left_linear: bool = False):
        super().__init__("swap_quat", 2, [], label=label, left_linear=left_linear)

    def _define(self):
        qc = QuantumCircuit(3, name=self.name)
        qc.swap(0, 1)
        self.definition = qc

class QuatCXGate(ControlledQuatGate):
    def __init__(self, label: str | None = None, left_linear: bool = False, ctrl_state: int | str | None = None, *, _base_label = None):
        x_gate = QuatXGate(label=_base_label, left_linear=left_linear)
        cx_gate = x_gate.control(1, label=label, ctrl_state=ctrl_state)
        super().__init__(
            cx_gate.name,
            cx_gate.num_quat_qubits,
            cx_gate.params,
            cx_gate.label,
            cx_gate.left_linear,
            cx_gate.num_ctrl_qubits,
            cx_gate.definition,
            cx_gate.ctrl_state,
            base_gate=x_gate,
            _base_label=_base_label
        )

class QuatCCXGate(ControlledQuatGate):
    def __init__(self, label: str | None = None, left_linear: bool = False, ctrl_state: int | str | None = None, *, _base_label = None):
        x_gate = QuatXGate(label=_base_label, left_linear=left_linear)
        cx_gate = x_gate.control(2, label=label, ctrl_state=ctrl_state)
        super().__init__(
            cx_gate.name,
            cx_gate.num_quat_qubits,
            cx_gate.params,
            cx_gate.label,
            cx_gate.left_linear,
            cx_gate.num_ctrl_qubits,
            cx_gate.definition,
            cx_gate.ctrl_state,
            base_gate=x_gate,
            _base_label=_base_label
        )

class QuatMCXGate(ControlledQuatGate):
    def __init__(self, num_ctrl_qubits: int, label: str | None = None, left_linear: bool = False, ctrl_state: int | str | None = None, *, _base_label = None):
        x_gate = QuatXGate(label=_base_label, left_linear=left_linear)
        mcx_gate = x_gate.control(num_ctrl_qubits, label=label, ctrl_state=ctrl_state)
        super().__init__(
            mcx_gate.name,
            mcx_gate.num_quat_qubits,
            mcx_gate.params,
            mcx_gate.label,
            mcx_gate.left_linear,
            mcx_gate.num_ctrl_qubits,
            mcx_gate.definition,
            mcx_gate.ctrl_state,
            base_gate=x_gate,
            _base_label=_base_label
        )

class QuatCRYGate(ControlledQuatGate):
    def __init__(self, theta: ParameterValueType, label: str | None = None, left_linear: bool = False, ctrl_state: int | str | None = None, *, _base_label = None):
        ry_gate = QuatRYGate(theta, label=_base_label, left_linear=left_linear)
        cry_gate = ry_gate.control(1, label=label, ctrl_state=ctrl_state)
        super().__init__(
            cry_gate.name,
            cry_gate.num_quat_qubits,
            cry_gate.params,
            cry_gate.label,
            cry_gate.left_linear,
            cry_gate.num_ctrl_qubits,
            cry_gate.definition,
            cry_gate.ctrl_state,
            base_gate=ry_gate,
            _base_label=_base_label
        )

class QuatMCRYGate(ControlledQuatGate):
    def __init__(self, theta: ParameterValueType, num_ctrl_qubits: int, label: str | None = None, left_linear: bool = False, ctrl_state: int | str | None = None, *, _base_label = None):
        ry_gate = QuatRYGate(theta, label=_base_label, left_linear=left_linear)
        mcry_gate = ry_gate.control(num_ctrl_qubits, label=label, ctrl_state=ctrl_state)
        super().__init__(
            mcry_gate.name,
            mcry_gate.num_quat_qubits,
            mcry_gate.params,
            mcry_gate.label,
            mcry_gate.left_linear,
            mcry_gate.num_ctrl_qubits,
            mcry_gate.definition,
            mcry_gate.ctrl_state,
            base_gate=ry_gate,
            _base_label=_base_label
        )

class QuatCPhaseGate(ControlledQuatGate):
    def __init__(self, q: quaternion, label: str | None = None, left_linear: bool = False, ctrl_state: int | str | None = None, *, _base_label = None):
        p_gate = QuatPhaseGate(q, label=_base_label, left_linear=left_linear)
        cp_gate = p_gate.control(1, label=label, ctrl_state=ctrl_state)
        super().__init__(
            cp_gate.name,
            cp_gate.num_quat_qubits,
            cp_gate.params,
            cp_gate.label,
            cp_gate.left_linear,
            cp_gate.num_ctrl_qubits,
            cp_gate.definition,
            cp_gate.ctrl_state,
            base_gate=p_gate,
            _base_label=_base_label
        )

class QuatMCPhaseGate(ControlledQuatGate):
    def __init__(self, q: quaternion, num_ctrl_qubits: int, label: str | None = None, left_linear: bool = False, ctrl_state: int | str | None = None, *, _base_label = None):
        p_gate = QuatPhaseGate(q, label=_base_label, left_linear=left_linear)
        mcp_gate = p_gate.control(num_ctrl_qubits, label=label, ctrl_state=ctrl_state)
        super().__init__(
            mcp_gate.name,
            mcp_gate.num_quat_qubits,
            mcp_gate.params,
            mcp_gate.label,
            mcp_gate.left_linear,
            mcp_gate.num_ctrl_qubits,
            mcp_gate.definition,
            mcp_gate.ctrl_state,
            base_gate=p_gate,
            _base_label=_base_label
        )

class QQFTGate(QuatGate):
    def __init__(self, num_qubits: int, n: list[float], left_linear: bool = False):
        if len(n) != 3:
            raise CircuitError("Vector n has to be 3-dimensional.")
        if n == [0, 0, 0]:
            raise CircuitError("Vector n cannot be zero.")
        super().__init__("qqft", num_qubits, n, left_linear=left_linear)

    def _define(self):
        linearity = Linearity.LEFT if self.left_linear else Linearity.RIGHT
        qc = QuatQuantumCircuit(self.num_quat_qubits, name=self.name, linearity=linearity)
        mu = quaternion(0, *self.params).normalized()

        for n in reversed(range(self.num_quat_qubits)):
            qc.h(n)
            for k in reversed(range(n)):
                qc.cp(np.exp(mu*np.pi/(2**(n-k))), k, n)

        for qubit in range(self.num_quat_qubits//2):
            qc.swap(qubit, self.num_quat_qubits-qubit-1)
        
        if self.left_linear:
            qc = qc.reverse_quat_ops()
        
        self.definition = qc

class QuatQuantumCircuit(QuantumCircuit):
    def __init__(
        self,
        *regs: Register | int | Sequence[Bit],
        name: str | None = None,
        global_phase: ParameterValueType = 0,
        linearity: Linearity = Linearity.RIGHT_AND_LEFT,
        metadata: dict | None = None,
        inputs: Iterable[expr.Var] = (),
        captures: Iterable[expr.Var | expr.Stretch] = (),
        declarations: Mapping[expr.Var, expr.Expr] | Iterable[Tuple[expr.Var, expr.Expr]] = (),
    ):
        if linearity == Linearity.RIGHT_AND_LEFT:
            n = 2
        elif linearity == Linearity.RIGHT or linearity == Linearity.LEFT:
            n = 1
        else:
            raise CircuitError("Incorrect value of the argument 'linearity'.")
        self.ancilla = QuantumRegister(n, "ancilla")
        self.linearity = linearity
        super().__init__(
            *regs,
            name=name,
            global_phase=global_phase,
            metadata=metadata,
            inputs=inputs,
            captures=captures,
            declarations=declarations
        )
        self.add_register(self.ancilla)
        if linearity == Linearity.RIGHT_AND_LEFT:
            super().h(self.ancilla[0])
            super().cx(self.ancilla[0], self.ancilla[1])

    def append(
        self,
        instruction: Operation | CircuitInstruction,
        qargs: Sequence[QubitSpecifier] | None = None,
        cargs: Sequence[ClbitSpecifier] | None = None,
        *,
        copy: bool = True,
    ) -> InstructionSet:
        if(isinstance(instruction, QuatGate)):
            if instruction.left_linear and self.linearity == Linearity.RIGHT:
                raise CircuitError("Attempting to append a left-linear gate to a right-linear circuit.")
            if not instruction.left_linear and self.linearity == Linearity.LEFT:
                raise CircuitError("Attempting to append a right-linear gate to a left-linear circuit.")
            qargs = qargs[:] + self.ancilla[:1]
            if instruction.left_linear and self.linearity == Linearity.RIGHT_AND_LEFT:
                ins = super().swap(self.ancilla[0], self.ancilla[1])
                for instruction in super().append(instruction=instruction, qargs=qargs, cargs=cargs, copy=copy)._instructions_iter():
                    ins.add(instruction)
                for instruction in super().swap(self.ancilla[0], self.ancilla[1])._instructions_iter():
                    ins.add(instruction)
            else:
                ins = super().append(instruction=instruction, qargs=qargs, cargs=cargs, copy=copy)
            return ins
        else:   
            return super().append(instruction=instruction, qargs=qargs, cargs=cargs, copy=copy)

    def reverse_quat_ops(self) -> QuatQuantumCircuit:
        reverse_circ = self.copy_empty_like(self.name + "_reverse")

        for instruction in reversed(self.data):
            operation = instruction.operation
            if isinstance(operation, QuatGate):
                operation = operation.reverse_quat_ops()
            reverse_circ._append(instruction.replace(operation=operation))

        reverse_circ._duration = self._duration
        reverse_circ._unit = self._unit
        return reverse_circ

    def x(self, qubit: QubitSpecifier, left_linear: bool = False) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatXGate(left_linear=left_linear), [qubit], copy=False)

    def y(self, qubit: QubitSpecifier, left_linear: bool = False) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatYGate(left_linear=left_linear), [qubit], copy=False)

    def z(self, qubit: QubitSpecifier, left_linear: bool = False) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatZGate(left_linear=left_linear), [qubit], copy=False)

    def w(self, qubit: QubitSpecifier, left_linear: bool = False) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatWGate(left_linear=left_linear), [qubit], copy=False)

    def v(self, qubit: QubitSpecifier, left_linear: bool = False) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatVGate(left_linear=left_linear), [qubit], copy=False)
    
    def h(self, qubit: QubitSpecifier, left_linear: bool = False) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatHGate(left_linear=left_linear), [qubit], copy=False)
    
    def ry(self, theta: ParameterValueType, qubit: QubitSpecifier, left_linear: bool = False) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatRYGate(theta, left_linear=left_linear), [qubit], copy=False)

    def s(self, qubit: QubitSpecifier, left_linear: bool = False) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatSGate(left_linear=left_linear), [qubit], copy=False)

    def sj(self, qubit: QubitSpecifier, left_linear: bool = False) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatSjGate(left_linear=left_linear), [qubit], copy=False)

    def sk(self, qubit: QubitSpecifier, left_linear: bool = False) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatSkGate(left_linear=left_linear), [qubit], copy=False)

    def sdg(self, qubit: QubitSpecifier, left_linear: bool = False) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatSdgGate(left_linear=left_linear), [qubit], copy=False)

    def sjdg(self, qubit: QubitSpecifier, left_linear: bool = False) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatSjdgGate(left_linear=left_linear), [qubit], copy=False)

    def skdg(self, qubit: QubitSpecifier, left_linear: bool = False) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatSkdgGate(left_linear=left_linear), [qubit], copy=False)

    def p(self, q: quaternion, qubit: QubitSpecifier, left_linear: bool = False) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatPhaseGate(q, left_linear=left_linear), [qubit], copy=False)

    def swap(self, qubit1: QubitSpecifier, qubit2: QubitSpecifier, left_linear: bool = False) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatSwapGate(left_linear=left_linear), [qubit1, qubit2], copy=False)

    def cx(
        self,
        control_qubit: QubitSpecifier,
        target_qubit: QubitSpecifier,
        label: str | None = None,
        left_linear: bool = False,
        ctrl_state: str | int | None = None,
    ) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatCXGate(label=label, left_linear=left_linear, ctrl_state=ctrl_state), [control_qubit, target_qubit], copy=False)

    def ccx(
        self,
        control_qubit1: QubitSpecifier,
        control_qubit2: QubitSpecifier,
        target_qubit: QubitSpecifier,
        label: str | None = None,
        left_linear: bool = False,
        ctrl_state: str | int | None = None,
    ) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatCCXGate(label=label, left_linear=left_linear, ctrl_state=ctrl_state), [control_qubit1, control_qubit2, target_qubit], copy=False)

    def mcx(
        self,
        control_qubits: Sequence[QubitSpecifier],
        target_qubit: QubitSpecifier,
        label: str | None = None,
        left_linear: bool = False,
        ctrl_state: str | int | None = None,
    ) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatMCXGate(
            len(control_qubits),
            label=label,
            left_linear=left_linear,
            ctrl_state=ctrl_state
        ), control_qubits[:] + [target_qubit], copy=False)

    def cry(
        self,
        theta: ParameterValueType,
        control_qubit: QubitSpecifier,
        target_qubit: QubitSpecifier,
        label: str | None = None,
        left_linear: bool = False,
        ctrl_state: str | int | None = None,
    ) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatCRYGate(theta, label=label, left_linear=left_linear, ctrl_state=ctrl_state), [control_qubit, target_qubit], copy=False)

    def mcry(
        self,
        theta: ParameterValueType,
        control_qubits: Sequence[QubitSpecifier],
        target_qubit: QubitSpecifier,
        label: str | None = None,
        left_linear: bool = False,
        ctrl_state: str | int | None = None,
    ) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        #ry_gate = QuatRYGate(theta, left_linear=left_linear)
        #mcry_gate = ry_gate.control(len(control_qubits), label=label, ctrl_state=ctrl_state)
        #return self.append(mcry_gate, control_qubits[:] + [target_qubit], copy=False)
        return self.append(QuatMCRYGate(
            theta,
            len(control_qubits),
            label=label,
            left_linear=left_linear,
            ctrl_state=ctrl_state
        ), control_qubits[:] + [target_qubit], copy=False)

    def cp(
        self,
        q: quaternion,
        control_qubit: QubitSpecifier,
        target_qubit: QubitSpecifier,
        label: str | None = None,
        left_linear: bool = False,
        ctrl_state: str | int | None = None,
    ) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatCPhaseGate(q, label=label, left_linear=left_linear, ctrl_state=ctrl_state), [control_qubit, target_qubit], copy=False)

    def mcp(
        self,
        q: quaternion,
        control_qubits: Sequence[QubitSpecifier],
        target_qubit: QubitSpecifier,
        label: str | None = None,
        left_linear: bool = False,
        ctrl_state: str | int | None = None,
    ) -> InstructionSet:
        if self.linearity == Linearity.RIGHT or self.linearity == Linearity.LEFT:
            left_linear = (self.linearity == Linearity.LEFT)
        return self.append(QuatMCPhaseGate(
            q,
            len(control_qubits),
            label=label,
            left_linear=left_linear,
            ctrl_state=ctrl_state
        ), control_qubits[:] + [target_qubit], copy=False)
    
def QuatStatevector(qc: QuatQuantumCircuit):
    state = Statevector(qc).data

    if qc.linearity == Linearity.RIGHT:
        n = len(state) // 2
        quat_state = np.zeros(n, dtype=quaternion)
        for i in range(n):
            quat_state[i] = quaternion(state[i].real, state[i].imag, -state[n+i].real, state[n+i].imag)
    elif qc.linearity == Linearity.LEFT:
        n = len(state) // 2
        quat_state = np.zeros(n, dtype=quaternion)
        for i in range(n):
            quat_state[i] = quaternion(state[i].real, state[i].imag, state[n+i].real, state[n+i].imag)
    else:
        n = len(state) // 4
        quat_state = np.zeros(n, dtype=quaternion)
        for i in range(n):
            quat_state[i] = np.sqrt(2)*quaternion(state[i].real, state[i].imag, -state[n+i].real, state[n+i].imag)

    return quat_state