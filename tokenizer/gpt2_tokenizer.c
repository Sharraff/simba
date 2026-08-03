#define _GNU_SOURCE
#include "gpt2_tokenizer.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TOK_HASH_CAP 131072

static unsigned int tok_hash(const char *s)
{
    unsigned int h = 5381;
    for (; *s; s++)
        h = ((h << 5) + h) + (unsigned char)*s;
    return h % TOK_HASH_CAP;
}

static int tok_hash_get(const struct gpt2_tokenizer *tok, const char *s)
{
    unsigned int h = tok_hash(s);
    for (int i = h; i < TOK_HASH_CAP; i++) {
        int id = tok->str_to_id[i];
        if (id < 0)
            return -1;
        if (strcmp(tok->token_to_str[id], s) == 0)
            return id;
    }
    return -1;
}

static void init_byte_maps(struct gpt2_tokenizer *tok)
{
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (!((b >= 33 && b <= 126) || b == 161 || b == 164 || b == 167 ||
              b == 168 || (b >= 170 && b <= 173) || b == 174 || b == 176 ||
              b == 177 || b == 182 || b == 183 || (b >= 187 && b <= 191) ||
              (b >= 193 && b <= 223) || (b >= 224 && b <= 255))) {
            tok->byte_encoder[b] = (unsigned char)(256 + n);
            tok->byte_decoder[256 + n] = (unsigned char)b;
            n++;
        } else {
            tok->byte_encoder[b] = (unsigned char)b;
            tok->byte_decoder[b] = (unsigned char)b;
        }
    }
}

static char *read_file(const char *path, size_t *out_len)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;

    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz < 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);

    char *buf = malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    buf[sz] = '\0';
    fclose(f);
    if (out_len)
        *out_len = (size_t)sz;
    return buf;
}

static int load_vocab_json(struct gpt2_tokenizer *tok, const char *path)
{
    size_t len = 0;
    char *json = read_file(path, &len);
    if (!json)
        return -1;

    tok->vocab_size = 0;
    for (char *p = json; *p; p++) {
        if (strncmp(p, "\"", 1) == 0) {
            char *key = p + 1;
            char *end = strchr(key, '"');
            if (!end)
                continue;
            *end = '\0';
            char *colon = strchr(end + 1, ':');
            if (!colon)
                continue;
            int id = (int)strtol(colon + 1, NULL, 10);
            if (id >= tok->vocab_size)
                tok->vocab_size = id + 1;
            p = colon + 1;
        }
    }

    tok->token_to_str = calloc((size_t)tok->vocab_size, sizeof(char *));
    tok->str_to_id = malloc((size_t)TOK_HASH_CAP * sizeof(int));
    if (!tok->token_to_str || !tok->str_to_id) {
        free(json);
        return -1;
    }
    for (int i = 0; i < TOK_HASH_CAP; i++)
        tok->str_to_id[i] = -1;

    for (char *p = json; *p; p++) {
        if (*p != '"')
            continue;
        char *key = p + 1;
        char *end = strchr(key, '"');
        if (!end)
            break;
        *end = '\0';
        char *colon = strchr(end + 1, ':');
        if (!colon)
            break;
        int id = (int)strtol(colon + 1, NULL, 10);
        if (id >= 0 && id < tok->vocab_size) {
            tok->token_to_str[id] = strdup(key);
            unsigned int h = tok_hash(key);
            while (tok->str_to_id[h % TOK_HASH_CAP] >= 0)
                h++;
            tok->str_to_id[h % TOK_HASH_CAP] = id;
        }
        p = colon + 1;
    }

    free(json);
    return 0;
}

static int load_merges(struct gpt2_tokenizer *tok, const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;

    char line[512];
    if (!fgets(line, sizeof(line), f)) {
        fclose(f);
        return -1;
    }

    tok->merges_cap = 60000;
    tok->merges = calloc((size_t)tok->merges_cap, sizeof(char *));
    tok->num_merges = 0;

    while (fgets(line, sizeof(line), f)) {
        size_t n = strlen(line);
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r'))
            line[--n] = '\0';
        if (n == 0)
            continue;
        if (tok->num_merges >= tok->merges_cap)
            break;
        tok->merges[tok->num_merges++] = strdup(line);
    }

    fclose(f);
    return 0;
}

int gpt2_tokenizer_load(
    struct gpt2_tokenizer *tok,
    const char *vocab_path,
    const char *merges_path
)
{
    if (!tok || !vocab_path || !merges_path)
        return -1;

    memset(tok, 0, sizeof(*tok));
    init_byte_maps(tok);

    if (load_vocab_json(tok, vocab_path) != 0)
        return -1;
    if (load_merges(tok, merges_path) != 0) {
        gpt2_tokenizer_free(tok);
        return -1;
    }
    return 0;
}

void gpt2_tokenizer_free(struct gpt2_tokenizer *tok)
{
    if (!tok)
        return;

    if (tok->token_to_str) {
        for (int i = 0; i < tok->vocab_size; i++)
            free(tok->token_to_str[i]);
        free(tok->token_to_str);
    }
    free(tok->str_to_id);
    if (tok->merges) {
        for (int i = 0; i < tok->num_merges; i++)
            free(tok->merges[i]);
        free(tok->merges);
    }
    memset(tok, 0, sizeof(*tok));
}

static void bytes_to_bpe_chars(
    const struct gpt2_tokenizer *tok,
    const char *bytes,
    int n,
    char *out,
    size_t cap
)
{
    size_t w = 0;
    for (int i = 0; i < n; i++) {
        unsigned char b = (unsigned char)bytes[i];
        unsigned char e = tok->byte_encoder[b];
        if (e < 128) {
            if (w + 1 >= cap)
                return;
            out[w++] = (char)e;
        } else {
            char pair[8];
            snprintf(pair, sizeof(pair), "%d", (int)e);
            size_t plen = strlen(pair);
            if (w + plen >= cap)
                return;
            memcpy(out + w, pair, plen);
            w += plen;
        }
    }
    out[w] = '\0';
}

static void bpe_merge_token(char *token, const struct gpt2_tokenizer *tok)
{
    if (!token[0])
        return;

    char *parts[256];
    int np = 0;
    char buf[1024];
    strncpy(buf, token, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';

    char *save = NULL;
    char *p = strtok_r(buf, " ", &save);
    while (p && np < 256) {
        parts[np++] = p;
        p = strtok_r(NULL, " ", &save);
    }
    if (np == 0)
        return;

    int changed = 1;
    while (changed && np > 1) {
        changed = 0;
        int best = -1;
        int best_rank = tok->num_merges + 1;

        for (int i = 0; i < np - 1; i++) {
            char pair[512];
            snprintf(pair, sizeof(pair), "%s %s", parts[i], parts[i + 1]);
            for (int m = 0; m < tok->num_merges; m++) {
                if (strcmp(tok->merges[m], pair) == 0) {
                    if (m < best_rank) {
                        best_rank = m;
                        best = i;
                    }
                    break;
                }
            }
        }

        if (best >= 0) {
            char merged[512];
            snprintf(merged, sizeof(merged), "%s%s", parts[best], parts[best + 1]);
            parts[best] = merged;
            for (int j = best + 1; j < np - 1; j++)
                parts[j] = parts[j + 1];
            np--;
            changed = 1;
        }
    }

    token[0] = '\0';
    for (int i = 0; i < np; i++) {
        if (i)
            strncat(token, " ", 1024 - strlen(token) - 1);
        strncat(token, parts[i], 1024 - strlen(token) - 1);
    }
}

int gpt2_tokenizer_encode(
    const struct gpt2_tokenizer *tok,
    const char *text,
    int32_t *out_ids,
    int max_ids
)
{
    if (!tok || !text || !out_ids || max_ids <= 0)
        return -1;

    int n = 0;
    const char *p = text;

    while (*p && n < max_ids) {
        while (*p && isspace((unsigned char)*p))
            p++;
        if (!*p)
            break;

        char chunk[256];
        int ci = 0;
        while (*p && !isspace((unsigned char)*p) && ci < (int)sizeof(chunk) - 1)
            chunk[ci++] = *p++;
        chunk[ci] = '\0';

        char bpe[1024];
        bytes_to_bpe_chars(tok, chunk, ci, bpe, sizeof(bpe));
        bpe_merge_token(bpe, tok);

        char *save = NULL;
        char *piece = strtok_r(bpe, " ", &save);
        while (piece && n < max_ids) {
            int id = tok_hash_get(tok, piece);
            if (id < 0) {
                char raw[8];
                snprintf(raw, sizeof(raw), "%s", piece);
                id = tok_hash_get(tok, raw);
            }
            if (id >= 0)
                out_ids[n++] = (int32_t)id;
            piece = strtok_r(NULL, " ", &save);
        }
    }

    return n;
}

int gpt2_tokenizer_decode(
    const struct gpt2_tokenizer *tok,
    const int32_t *ids,
    int n_ids,
    char *out_text,
    size_t out_cap
)
{
    if (!tok || !ids || !out_text || out_cap == 0)
        return -1;

    out_text[0] = '\0';

    for (int i = 0; i < n_ids; i++) {
        int id = ids[i];
        if (id < 0 || id >= tok->vocab_size || !tok->token_to_str[id])
            continue;

        strncat(out_text, tok->token_to_str[id], out_cap - strlen(out_text) - 1);
    }

    return (int)strlen(out_text);
}
