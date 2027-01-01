#pragma once
#include <json-c/json.h>
#include "ck_serving_v8.h"

/* The HTTP host owns the JSON runtime and all objects passed across this ABI.
 * Keep the v1 slot order fixed. Use the installed declarations for signatures. */
struct CKServingJsonV1 {
#define CK_JSON_FN(name) __typeof__(&name) name;
#include "ck_serving_json_v8.def"
#undef CK_JSON_FN
};
