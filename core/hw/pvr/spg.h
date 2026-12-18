// FlycastA1Up changes, 2026-12-18. Copyright (C) 2026 Francesco Orabona.
#pragma once
#include "ta_ctx.h"

extern float SH4SpeedPercent;

bool spg_Init();
void spg_Term();
void spg_Reset(bool Manual);
void spg_Serialize(Serializer& ser);
void spg_Deserialize(Deserializer& deser);

void CalculateSync();
void read_lightgun_position(int x, int y);
void scheduleRenderDone(TA_context *cntx);
void rescheduleSPG();
