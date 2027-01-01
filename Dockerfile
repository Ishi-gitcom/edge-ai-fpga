FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

RUN apt-get update && apt-get install -y \
    verilator g++ make python3 python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/*

COPY . /app

RUN python3 -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir numpy fastapi uvicorn pydantic

ENV PATH="/opt/venv/bin:$PATH"

# Compile Verilator RTL shared library inside container build
RUN cd /app/system && \
    verilator -O3 --cc ../rtl/conv1d_parallel.sv --exe fpga_driver.cpp \
    -CFLAGS "-fPIC -shared" -LDFLAGS "-shared" -o libfpga_accel.so --build && \
    cp obj_dir/libfpga_accel.so .

EXPOSE 8000
CMD ["uvicorn", "system.inference_service:app", "--host", "0.0.0.0", "--port", "8000"]
