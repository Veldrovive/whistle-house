"""Does esp-ppq turn the offline port graph into a streaming .espdl on its own?
cd scratch/espdl && venv/bin/python stream_try.py humnet-long-gate-ft [frames per call]"""
import shutil, sys, torch
from esp_ppq.api import espdl_quantize_onnx
from esp_ppq.api.setting import QuantizationSettingFactory
from torch.utils.data import DataLoader

name = sys.argv[1]
frames = int(sys.argv[2]) if len(sys.argv) > 2 else 1
data = torch.load(f"{name}/data.pt", weights_only=False)
st = data["stack"]
def stack(x):
    a, b = x[..., st["idx"]], x[..., st["idx"] + 1]
    y = a + st["frac"] * (b - a)
    floor = x.amin(-1, keepdim=True).unsqueeze(-1)
    return torch.where(st["valid"], y, floor).permute(0, 2, 1, 3).contiguous()
calib = [stack(x[None]) for x in data["calib"][:64]]
shutil.copy(f"{name}/port.onnx", f"{name}/work_stream.onnx")
setting = QuantizationSettingFactory.espdl_setting()
setting.quantize_activation_setting.calib_algorithm = "mse"
espdl_quantize_onnx(f"{name}/work_stream.onnx", f"{name}/{name}_mse_stream{frames}.espdl", DataLoader(calib, batch_size=None), len(calib),
    input_shape=list(calib[0].shape), inputs=[calib[0]], target="esp32p4", num_of_bits=8, setting=setting, device="cpu",
    error_report=False, export_test_values=False, auto_streaming=True, streaming_input_shape=[1, calib[0].shape[1], frames, calib[0].shape[3]], verbose=0)
print("STREAM-EXPORT-OK")
