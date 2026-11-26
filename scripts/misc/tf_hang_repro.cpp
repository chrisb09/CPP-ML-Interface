// Standalone repro of the PhyDLL DL client's TF sequence (probe session ->
// import with pin -> real session -> batched SessionRun) without MPI and
// without libtorch, to isolate the hang seen in the MPMD client.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

extern "C" {
#include "tensorflow/c/c_api.h"
}

static double secs(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char **argv) {
    if (argc < 2) {
        printf("usage: %s <model.pb> [use_probe=1] [batch=14]\n", argv[0]);
        return 2;
    }
    const int use_probe = argc > 2 ? std::atoi(argv[2]) : 1;
    const int batch = argc > 3 ? std::atoi(argv[3]) : 14;

    std::ifstream f(argv[1], std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string blob = ss.str();
    printf("model blob: %zu bytes, use_probe=%d batch=%d\n", blob.size(), use_probe, batch);

    TF_Status *st = TF_NewStatus();
    TF_Graph *graph = TF_NewGraph();
    TF_ImportGraphDefOptions *iopts = TF_NewImportGraphDefOptions();
    TF_SessionOptions *sopts = TF_NewSessionOptions();

    static const uint8_t allow_growth[4] = {0x32, 0x02, 0x20, 0x01};
    TF_SetConfig(sopts, (const void *)allow_growth, 4, st);
    if (TF_GetCode(st) != TF_OK) { printf("config error: %s\n", TF_Message(st)); return 1; }

    if (use_probe) {
        auto t0 = std::chrono::steady_clock::now();
        TF_Status *pst = TF_NewStatus();
        TF_Session *probe = TF_NewSession(graph, sopts, pst);
        TF_DeviceList *dl = TF_SessionListDevices(probe, pst);
        int gpus = 0;
        const int n = TF_DeviceListCount(dl);
        for (int i = 0; i < n; ++i) {
            if (std::strcmp(TF_DeviceListType(dl, i, pst), "GPU") == 0) ++gpus;
        }
        printf("probe: %d devices (%d GPUs) in %.1fs\n", n, gpus, secs(t0));
        TF_DeleteDeviceList(dl);
        TF_CloseSession(probe, pst);
        TF_DeleteSession(probe, pst);
        TF_DeleteStatus(pst);
    }

    TF_ImportGraphDefOptionsSetDefaultDevice(iopts, "/GPU:0");
    TF_Buffer buf;
    std::memset(&buf, 0, sizeof(buf));
    buf.length = blob.size();
    buf.data = blob.data();
    auto t1 = std::chrono::steady_clock::now();
    TF_GraphImportGraphDef(graph, &buf, iopts, st);
    printf("import rc=%d (%.1fs)\n", TF_GetCode(st), secs(t1));
    if (TF_GetCode(st) != TF_OK) return 1;

    auto t2 = std::chrono::steady_clock::now();
    TF_Session *sess = TF_NewSession(graph, sopts, st);
    printf("session rc=%d (%.1fs)\n", TF_GetCode(st), secs(t2));

    TF_Output in_op = {TF_GraphOperationByName(graph, "keras_tensor"), 0};
    TF_Output out_op = {TF_GraphOperationByName(graph, "Identity"), 0};
    printf("ops: in=%p out=%p\n", (void *)in_op.oper, (void *)out_op.oper);
    if (!in_op.oper || !out_op.oper) return 1;

    std::vector<float> input(static_cast<size_t>(batch) * 6 * 16 * 64 * 3, 0.5f);
    int64_t dims[5] = {batch, 6, 16, 64, 3};
    TF_Tensor *tin = TF_NewTensor(TF_FLOAT, dims, 5, input.data(),
                                  input.size() * sizeof(float),
                                  [](void *, size_t, void *) {}, nullptr);
    TF_Tensor *tout = nullptr;
    printf("SessionRun...\n");
    std::fflush(stdout);
    auto t3 = std::chrono::steady_clock::now();
    TF_SessionRun(sess, nullptr, &in_op, &tin, 1, &out_op, &tout, 1,
                  nullptr, 0, nullptr, st);
    printf("SessionRun rc=%d in %.1fs, out elements=%lld\n", TF_GetCode(st), secs(t3),
           (long long)(tout ? TF_TensorElementCount(tout) : -1));
    if (TF_GetCode(st) != TF_OK) { printf("error: %s\n", TF_Message(st)); return 1; }

    // second run (steady state)
    auto t4 = std::chrono::steady_clock::now();
    TF_Tensor *tout2 = nullptr;
    TF_SessionRun(sess, nullptr, &in_op, &tin, 1, &out_op, &tout2, 1,
                  nullptr, 0, nullptr, st);
    printf("second run rc=%d in %.2fs\n", TF_GetCode(st), secs(t4));
    TF_DeleteTensor(tin);
    TF_DeleteTensor(tout);
    TF_DeleteTensor(tout2);
    printf("DONE\n");
    return 0;
}
