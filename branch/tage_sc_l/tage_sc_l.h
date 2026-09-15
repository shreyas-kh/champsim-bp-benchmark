#ifndef BRANCH_TAGE_SC_L_H
#define BRANCH_TAGE_SC_L_H

#include <cstdint>

#include "address.h"
#include "modules.h"

// TAGE-SC-L (Seznec), adapted for ChampSim by Alberto Ros / Daniel Jimenez.
// Ported to the modern class-based module interface.
// NOTE: single-core only - the predictor state lives in file-scope globals.
class tage_sc_l : champsim::modules::branch_predictor
{
public:
  using branch_predictor::branch_predictor;

  void initialize_branch_predictor();
  bool predict_branch(champsim::address ip);
  void last_branch_result(champsim::address ip, champsim::address branch_target, bool taken, uint8_t branch_type);
};

#endif
