"""Run a three-level SCRFD ONNX face detector with an existing glasses classifier."""

import cv2
import numpy as np
import onnxruntime as ort

from test_glasses import GlassesPredictor
from wrist_motion import MAX_PEOPLE


STRIDES = (8, 16, 32)


class ScrfdGlassesPredictor(GlassesPredictor):
    def __init__(self, models_dir, detector_path, *, input_size=960):
        super().__init__(models_dir)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        # Dynamic SCRFD exports can retain nominal output shapes in their metadata.
        # The output sizes are checked against the actual input dimensions below.
        options.log_severity_level = 3
        self.session = ort.InferenceSession(detector_path.read_bytes(), options,
                                            providers=["CPUExecutionProvider"])
        model_input, = self.session.get_inputs()
        self.input_name = model_input.name
        fixed_height, fixed_width = model_input.shape[-2:]
        self.height = fixed_height if isinstance(fixed_height, int) else input_size
        self.width = fixed_width if isinstance(fixed_width, int) else input_size
        if any(size <= 0 or size % 32 for size in (self.height, self.width)):
            raise ValueError("SCRFD input dimensions must be positive multiples of 32.")
        if len(self.session.get_outputs()) not in (6, 9):
            raise ValueError("Expected SCRFD with three scoring and box outputs, with optional landmarks.")
        self.anchors = []
        for stride in STRIDES:
            y, x = np.mgrid[:self.height // stride, :self.width // stride]
            locations = np.column_stack((x.ravel(), y.ravel())) * stride
            self.anchors.append(np.repeat(locations, repeats=2, axis=0))

    def detect_faces(self, image, *, threshold=.50):
        height, width = image.shape[:2]
        scale = min(self.width / width, self.height / height)
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        canvas[:resized_height, :resized_width] = cv2.resize(image, (resized_width, resized_height))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128., mean=(127.5, 127.5, 127.5), swapRB=True)
        outputs = self.session.run(None, {self.input_name: blob})
        boxes, confidences = [], []
        for stride, centers, scores, distances in zip(STRIDES, self.anchors, outputs[:3], outputs[3:6]):
            scores = scores.reshape(-1)
            distances = distances.reshape(-1, 4)
            if len(scores) != len(centers) or len(distances) != len(centers):
                raise ValueError("SCRFD outputs do not match the input size and anchor configuration.")
            chosen = np.flatnonzero(scores >= threshold)
            offsets = distances[chosen] * stride
            anchor = centers[chosen]
            boxes.extend(np.column_stack((anchor - offsets[:, :2], anchor + offsets[:, 2:])))
            confidences.extend(scores[chosen])
        if not boxes:
            return []

        scale_x, scale_y = resized_width / width, resized_height / height
        corners = np.rint(np.asarray(boxes) / [scale_x, scale_y, scale_x, scale_y]).astype(int)
        corners = corners.clip(0, [width, height, width, height])
        sizes = corners[:, 2:] - corners[:, :2]
        valid = (sizes >= 12).all(axis=1)
        corners = corners[valid]
        extents = np.column_stack((corners[:, :2], sizes[valid]))
        kept = cv2.dnn.NMSBoxes(extents.tolist(), np.asarray(confidences)[valid].tolist(),
                                float(threshold), .40)
        return [tuple(map(int, corners[index])) for index in np.asarray(kept).reshape(-1)[:MAX_PEOPLE]]
