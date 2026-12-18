#include "engine.h"
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    Engine engine;
    engine.load(argv[1]);
    auto ids = engine.tokenizer.encode(argv[2], engine.model.cfg.add_bos, engine.model.cfg.bos_token_id);
    engine.prefill(ids);
    for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? " " : "") << ids[i];
    std::cout << '\n' << std::setprecision(9);
    for (float value : engine.logits_buf) std::cout << value << ' ';
    std::cout << '\n';
}
