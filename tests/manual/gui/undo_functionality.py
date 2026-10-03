"""Manually exercise box-editor undo history in a Tk window.

Run from the repository root with `python -m tests.manual.gui.undo_functionality`.
This requires a working Tk desktop session.
"""

from core.editors import BoxEditor
import tkinter as tk

def exercise_undo_history():
    print("Testing Undo Functionality")
    print("=" * 40)

    # Create a test window and canvas
    root = tk.Tk()
    try:
        root.withdraw()
        canvas = tk.Canvas(root, width=400, height=400)
        editor = BoxEditor(canvas)

        print("Initial state:")
        boxes, labels = editor.get_boxes()
        print(f"Boxes: {len(boxes)}, History size: {len(editor.history_stack)}")

        print("\nAdding boxes, then undoing:")
        editor.set_boxes([[50, 50, 150, 150], [200, 200, 300, 300]], ["box1", "box2"])
        boxes, labels = editor.get_boxes()
        print(f"After adding: {len(boxes)} boxes, history size: {len(editor.history_stack)}")
        print(f"Coordinates: {boxes}; labels: {labels}")
        print(f"Undo result: {editor.undo()}")
        boxes, labels = editor.get_boxes()
        print(f"After undo: {len(boxes)} boxes, history size: {len(editor.history_stack)}")

        print("\nMoving a box, then undoing:")
        editor.set_boxes([[50, 50, 150, 150]], ["test"])
        editor._save_to_history()
        editor.boxes[0].move_by(10, 10)
        editor._redraw_all()
        print(f"After move: {editor.get_boxes()[0]}")
        print(f"Undo result: {editor.undo()}")
        print(f"After undo: {editor.get_boxes()[0]}")

        print("\nUndoing until the history is empty:")
        while editor.history_stack:
            print(f"Undo result: {editor.undo()}, remaining: {len(editor.history_stack)}")
        print(f"Undo when empty: {editor.undo()}")
    finally:
        root.destroy()

if __name__ == "__main__":
    exercise_undo_history()
