"""Portable fail-closed dispatch tests; native enforcement requires Linux integration."""

import sys
import time
import unittest
from unittest.mock import Mock, patch

from core.trainer import training_executor as executor
from core.trainer import training_linux_containment as policy
from core.trainer import training_run as domain
from tests.core.trainer.test_provider_execution import bootstrap


def compiled_filter(**profile):
    class Capture:
        def prctl(self, option, mode, encoded, first, second):
            if (option, mode, first, second) != (22, 2, 0, 0):
                raise AssertionError("unexpected filter installation")
            program = encoded._obj
            self.instructions = tuple((row.code, row.jt, row.jf, row.value)
                                      for row in program.filters[:program.length])
            return 0

    capture = Capture()
    policy._filter(capture, **profile)
    return capture.instructions


def evaluate_filter(instructions, *, architecture, syscall, argument=0, arguments=None):
    """Interpret only the bounded BPF subset emitted by the production builder."""
    fields = {0: syscall, 4: architecture}
    for i, value in enumerate(arguments if arguments is not None else (argument, 0, 0, 0, 0, 0)):
        fields[16 + i * 8] = value & 0xffffffff
        fields[20 + i * 8] = value >> 32
    if syscall < 0:
        raise AssertionError("invalid syscall")
    if not instructions or any(type(value) is not int or not 0 <= value <= 0xffffffff
                               for value in fields.values()):
        raise AssertionError("invalid seccomp input")
    accumulator = position = 0
    for _ in range(len(instructions) + 1):
        if not 0 <= position < len(instructions):
            raise AssertionError("filter escaped instruction bounds")
        code, yes, no, value = instructions[position]
        if code == 0x20 and value in fields:
            accumulator = fields[value]
            position += 1
        elif code in (0x15, 0x45):
            condition = accumulator == value if code == 0x15 else bool(accumulator & value)
            position += 1 + (yes if condition else no)
        elif code == 0x06:
            return value
        else:
            raise AssertionError("unsupported BPF instruction")
    raise AssertionError("filter exceeded interpretation bound")


class ProductionFilterTests(unittest.TestCase):
    def test_gpu_commands_do_not_change_cpu_or_unrelated_syscalls(self):
        cpu = compiled_filter(writable=True, framework=True)
        gpu = compiled_filter(writable=True, framework=True, gpu=True)
        for number in (16, 41, 42, 59, 165, 272):
            for command in (0xc020470d, 0x5413, 0xffffffff):
                args = (17, command, 0, 0, 0, 0)
                self.assertEqual(evaluate_filter(cpu, architecture=0xc000003e, syscall=number,
                                                 arguments=args), 0x50001)
                expected = 0x7fff0000 if (number, command) == (16, 0xc020470d) else 0x50001
                self.assertEqual(evaluate_filter(gpu, architecture=0xc000003e, syscall=number,
                                                 arguments=args), expected)

    def test_writable_framework_filter_only_permits_same_process_pthreads(self):
        instructions = compiled_filter(writable=True, framework=True)
        allowed, rejected = 0x7fff0000, 0x50001

        def syscall(number, argument=0):
            return evaluate_filter(instructions, architecture=0xc000003e, syscall=number, argument=argument)

        pthread = 0x3d0f00
        self.assertEqual(syscall(56, pthread), allowed)
        for flags in (0, 17, pthread & ~0x10000, pthread | 0x10000000, pthread | 0x100000000):
            self.assertEqual(syscall(56, flags), rejected)
        self.assertEqual(syscall(435), 0x50026)
        for number in (41, 57, 58, 59, 101, 165, 272, 308, 322, 429):
            self.assertEqual(syscall(number), rejected)
        for profile in ({}, {"writable": True}):
            self.assertEqual(evaluate_filter(compiled_filter(**profile),
                architecture=0xc000003e, syscall=56, argument=pthread), rejected)

    def test_posix_mqueue_family_and_adjacent_scope_use_real_emitted_filter(self):
        instructions = compiled_filter()
        for number in range(240, 246):
            with self.subTest(syscall=number):
                self.assertEqual(evaluate_filter(instructions, architecture=0xc000003e,
                                                syscall=number), 0x50001)
                self.assertEqual(evaluate_filter(instructions, architecture=0xc000003e,
                                                syscall=0x40000000 | number), 0x80000000)
                for architecture in (0x40000003, 0xc00000b7, 0):
                    self.assertEqual(evaluate_filter(instructions, architecture=architecture,
                                                    syscall=number), 0x80000000)
        for number in (29, 64, 65, 66, 68, 69, 70, 71, 132, 235, 261, 280, 246, 239):
            self.assertEqual(evaluate_filter(instructions, architecture=0xc000003e, syscall=number), 0x50001)
        # A harmless native identity query remains available.
        for number in (39,):
            self.assertEqual(evaluate_filter(instructions, architecture=0xc000003e, syscall=number), 0x7fff0000)

    def test_closed_dispatch_unknown_numbers_and_argument_rules(self):
        instructions = compiled_filter()
        def decision(number, args=(0, 0, 0, 0, 0, 0)):
            return evaluate_filter(instructions, architecture=0xc000003e, syscall=number, arguments=args)
        special = {1, 2, 9, 20, 157, 202, 257}
        reviewed = {
            0, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 17, 19, 21, 23, 24, 25, 28,
            35, 39, 60, 63, 79, 89, 96, 97, 98, 100, 102, 104, 107, 108, 110, 115,
            118, 120, 121, 124, 127, 130, 131, 186, 201, 204, 217, 219, 228, 229, 230,
            231, 262, 267, 270, 271, 318,
        }
        self.assertEqual(policy._READ_ONLY_CALLS, reviewed)
        for number in (*range(1024), 0x3fffffff, 0x7fffffff, 0xffffffff):
            if number & 0x40000000:
                expected = 0x80000000
            elif number in reviewed:
                expected = 0x7fff0000
            elif number in special:
                continue
            else:
                expected = 0x50001
            self.assertEqual(decision(number), expected, number)
        for number in (1, 20):
            for fd in range(8):
                self.assertEqual(decision(number, (fd, 0, 0, 0, 0, 0)),
                                 0x7fff0000 if fd in (2, 4) else 0x50001)
        for number, position in ((2, 1), (257, 2)):
            for flags in (0, 0x80000, 0x20000, 1, 2, 0x40, 0x200, 0x400, 0x410000):
                args = [0] * 6; args[position] = flags
                self.assertEqual(decision(number, args), 0x50001 if flags & 0x400643 else 0x7fff0000)
        for protection in (1, 2, 3):
            for flags in (1, 2, 3, 0x22):
                self.assertEqual(decision(9, (0, 4096, protection, flags, 0, 0)),
                                 0x50001 if protection & 2 and flags & 1 else 0x7fff0000)
        for operation in (0, 1, 6, 128, 129, 137):
            self.assertEqual(decision(202, (0, operation, 0, 0, 0, 0)),
                             0x7fff0000 if operation & 128 else 0x50001)
        for option in (1, 21, 22, 38, 39):
            self.assertEqual(decision(157, (option, 0, 0, 0, 0, 0)),
                             0x7fff0000 if option in (21, 39) else 0x50001)

    def test_effect_families_cannot_acquire_unreviewed_authority(self):
        families = {
            "metadata": (90, 91, 92, 93, 94, 132, 188, 189, 190, 197, 198, 199, 235, 260, 261, 268, 280, 452),
            "files_and_aliases": (18, 40, 76, 77, 82, 83, 84, 85, 86, 87, 88, 258, 259, 263, 264, 265, 266, 285, 316, 326),
            "descriptor_acquisition": (16, 22, 32, 33, 72, 213, 253, 282, 283, 284, 290, 291, 292, 293, 294, 303, 304, 319, 438, 447),
            "ipc_network": (*range(29, 32), *range(41, 56), *range(64, 72), 220, *range(240, 246)),
            "process_privilege": (56, 57, 58, 59, 62, 101, 105, 106, 109, 112, 113, 114, 116, 117, 119, 122, 123, 126, 155, 160, 161, 165, 166, 234, 272, 302, 308, 310, 311, 322, 424, 434, 435, 442),
            "kernel_interfaces": (206, 207, 208, 209, 210, 248, 249, 250, 298, 317, 321, 323, 425, 426, 427),
        }
        instructions = compiled_filter()
        for family, numbers in families.items():
            for number in numbers:
                with self.subTest(family=family, syscall=number):
                    self.assertEqual(evaluate_filter(instructions, architecture=0xc000003e,
                                                     syscall=number), 0x50001)

    def test_timestamp_family_and_getpid_control_use_real_emitted_filter(self):
        instructions = compiled_filter()
        for number in (132, 235, 261, 280):
            with self.subTest(syscall=number):
                self.assertEqual(evaluate_filter(instructions, architecture=0xc000003e,
                                                syscall=number), 0x50001)
        self.assertEqual(evaluate_filter(instructions, architecture=0xc000003e, syscall=39), 0x7fff0000)

    def test_alternate_architecture_and_x32_timestamp_calls_are_killed(self):
        instructions = compiled_filter()
        for number in (132, 235, 261, 280, 39):
            with self.subTest(syscall=number):
                self.assertEqual(evaluate_filter(instructions, architecture=0xc000003e,
                                                syscall=0x40000000 | number), 0x80000000)
                for architecture in (0x40000003, 0xc00000b7, 0, number):
                    self.assertEqual(evaluate_filter(instructions, architecture=architecture,
                                                    syscall=number), 0x80000000)

    def test_interpreter_rejects_unknown_loads_opcodes_and_escaped_branches(self):
        for instructions in (((0x20, 0, 0, 80),), ((0x99, 0, 0, 0),), ((0x15, 255, 255, 0),)):
            with self.subTest(instructions=instructions), self.assertRaises(AssertionError):
                evaluate_filter(instructions, architecture=0xc000003e, syscall=261)
        with self.assertRaises(AssertionError):
            evaluate_filter(compiled_filter(), architecture=261, syscall=-1)


class LinuxContainmentGuards(unittest.TestCase):
    def test_windows_provider_refused_before_consuming_creation(self):
        with patch.object(sys, "platform", "win32"):
            with self.assertRaises(domain.TrainingRunError) as caught:
                executor._launch(object(), bootstrap(), time.monotonic() + 5, verified=True)
        self.assertEqual(caught.exception.code, "executor_unavailable")

    def test_unknown_or_missing_abi_refused_without_applying_parent_policy(self):
        for abi in (-1, 0, 1, 2, 9, 100):
            api = Mock()
            api.syscall.return_value = abi
            with patch.object(sys, "platform", "linux"), patch.object(policy.platform, "machine", return_value="x86_64"), \
                    patch.object(policy.os, "geteuid", return_value=1001, create=True), patch.object(policy.c, "CDLL", return_value=api):
                with self.assertRaises(policy.ContainmentUnavailable):
                    policy.probe()
            api.prctl.assert_not_called()

    def test_probe_never_confines_or_changes_parent(self):
        api = Mock()
        api.syscall.return_value = 8
        with patch.object(sys, "platform", "linux"), patch.object(policy.platform, "machine", return_value="x86_64"), \
                patch.object(policy.os, "geteuid", return_value=1001, create=True), patch.object(policy.c, "CDLL", return_value=api):
            self.assertEqual(policy.probe()[1], 8)
        api.prctl.assert_not_called()
