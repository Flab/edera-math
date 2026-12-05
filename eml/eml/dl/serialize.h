//
// Created by Fabio Gagliardi on 12/4/2026.
//
// saving and loading the parameters and the buffers of a module (binary file)
//
//  format (little-endian, as the machines where eml runs):
//    "EMLDL001"  uint32 count
//    count times:  uint32 name length, name, uint8 kind ('f' float, 'i' integer), uint8 element size,
//                  uint32 rank, int64 dims[rank], the values in row-major order
//
//  a problem with the file (missing, truncated, not an eml file, values that do not match the module)
//  is not a programming error: the functions print the reason on stderr and return false.
//  load() changes the module only when the whole file matches it
//

#ifndef EDERA_MATH_DL_SERIALIZE_H
#define EDERA_MATH_DL_SERIALIZE_H

#include "eml/dl/nn.h"

#include <cstdio>
#include <cstring>
#include <type_traits>



namespace eml::dl{



    /// a tensor read from a file, still on the host
    struct saved_tensor
    {
        string_t         name;
        char             kind      = 'f';
        uint8_t          elem_size = 4;
        shape_t          shape;
        array_t<uint8_t> bytes;
    };//----


    namespace detail{

        constexpr char serialize_magic[8] = {'E', 'M', 'L', 'D', 'L', '0', '0', '1'};

        template<typename V> bool write_pod(std::FILE *_f, const V &_v)
        {
            return std::fwrite(&_v, sizeof(V), 1, _f) == 1;
        }//()

        template<typename V> bool read_pod(std::FILE *_f, V &_v)
        {
            return std::fread(&_v, sizeof(V), 1, _f) == 1;
        }//()

        template<typename T> bool write_tensor(std::FILE *_f, const char *_name, const tensor<T> &_t)
        {
            const uint32_t len = uint32_t(std::strlen(_name));
            bool ok = write_pod(_f, len) && std::fwrite(_name, 1, len, _f) == len
                   && write_pod(_f, char(std::is_floating_point_v<T> ? 'f' : 'i'))
                   && write_pod(_f, uint8_t(sizeof(T)))
                   && write_pod(_f, uint32_t(_t.rank()));
            for (int64_t d : _t.shape())
                ok = ok && write_pod(_f, d);
            array_t<T> v = _t.to_host();
            return ok && std::fwrite(v.data(), sizeof(T), v.size(), _f) == v.size();
        }//()

        /// a parameter or a buffer of a module
        template<typename T> struct named_tensor
        {
            string_t  name;
            tensor<T> value;
        };//----

        template<typename T> array_t<named_tensor<T>> all_tensors(const module<T> &_m)
        {
            auto params  = _m.named_parameters();
            auto buffers = _m.named_buffers();
            array_t<named_tensor<T>> all = make_array<named_tensor<T>>(params.size() + buffers.size());
            for (auto &[name, p] : params)
                all.push(named_tensor<T>{name, p.value()});
            for (auto &[name, b] : buffers)
                all.push(named_tensor<T>{name, b});
            return all;
        }//()

    }//detail


    /// writes the parameters and the buffers of the module
    template<typename T> bool save(const module<T> &_m, const char *_path)
    {
        array_t<detail::named_tensor<T>> all = detail::all_tensors(_m);

        detail::file_guard g{std::fopen(_path, "wb")};
        if (!g.f)
            return detail::io_error("save: cannot open %s", _path);
        bool ok = std::fwrite(detail::serialize_magic, 1, 8, g.f) == 8 && detail::write_pod(g.f, uint32_t(all.size()));
        for (auto &[name, t] : all)
            ok = ok && detail::write_tensor(g.f, name.c_str(), t);
        ok = ok && std::fflush(g.f) == 0;
        return ok ? true : detail::io_error("save: error writing %s", _path);
    }//()


    /// reads all the tensors of a file (on the host) into _out
    inline bool load_tensors(const char *_path, array_t<saved_tensor> &_out)
    {
        detail::file_guard g{std::fopen(_path, "rb")};
        if (!g.f)
            return detail::io_error("load: cannot open %s", _path);

        char magic[8];
        if (std::fread(magic, 1, 8, g.f) != 8 || std::memcmp(magic, detail::serialize_magic, 8) != 0)
            return detail::io_error("load: %s is not an eml model file", _path);

        uint32_t count = 0;
        if (!detail::read_pod(g.f, count))
            return detail::io_error("load: %s is truncated", _path);

        _out = make_array<saved_tensor>(count);
        for (uint32_t i = 0; i < count; ++i) {
            saved_tensor t;
            uint32_t len = 0, rank = 0;
            if (!detail::read_pod(g.f, len) || len > 4096)
                return detail::io_error("load: %s is truncated or damaged", _path);
            char name[4097];
            if (std::fread(name, 1, len, g.f) != len)
                return detail::io_error("load: %s is truncated", _path);
            name[len] = '\0';
            t.name = string_t{name};

            if (!detail::read_pod(g.f, t.kind) || !detail::read_pod(g.f, t.elem_size) || !detail::read_pod(g.f, rank))
                return detail::io_error("load: %s is truncated", _path);
            if (rank > uint32_t(max_rank))
                return detail::io_error("load: rank %u in %s", rank, _path);

            int64_t n = 1;
            for (uint32_t d = 0; d < rank; ++d) {
                int64_t dim = 0;
                if (!detail::read_pod(g.f, dim))
                    return detail::io_error("load: %s is truncated", _path);
                if (dim < 0)
                    return detail::io_error("load: negative dimension in %s", _path);
                t.shape.push_back(dim);
                n *= dim;
            }

            const size_t bytes = size_t(n) * t.elem_size;
            t.bytes = filled_array<uint8_t>(bytes);
            if (bytes > 0 && std::fread(t.bytes.data(), 1, bytes, g.f) != bytes)
                return detail::io_error("load: %s is truncated", _path);
            _out.push(std::move(t));
        }
        return true;
    }//()


    /// loads the values into the parameters and the buffers of the module (same names and shapes).
    /// with _strict every value of the module must be in the file and every value of the file must be used.
    /// the module is changed only if the whole file matches
    template<typename T> bool load(module<T> &_m, const char *_path, bool _strict = true)
    {
        array_t<saved_tensor> file;
        if (!load_tensors(_path, file))
            return false;

        array_t<detail::named_tensor<T>> targets = detail::all_tensors(_m);
        array_t<const saved_tensor*> match = make_array<const saved_tensor*>(targets.size());
        size_t used = 0;
        const char kind = std::is_floating_point_v<T> ? 'f' : 'i';

        // first every check, then the copies
        for (auto &[name, t] : targets) {
            const saved_tensor *s = nullptr;
            for (const saved_tensor &f : file)
                if (f.name == name)
                    s = &f;
            match.push(s);
            if (s == nullptr) {
                if (_strict)
                    return detail::io_error("load: %s is not in %s", name.c_str(), _path);
                continue;
            }
            if (s->kind != kind || s->elem_size != sizeof(T))
                return detail::io_error("load: %s has another type in %s", name.c_str(), _path);
            if (s->shape != t.shape())
                return detail::io_error("load: %s is %s in the file and %s in the module",
                                        name.c_str(), EML_SHAPE(s->shape), EML_SHAPE(t.shape()));
            ++used;
        }
        if (_strict && used != file.size())
            return detail::io_error("load: %s has values that the module does not have", _path);

        for (size_t i = 0; i < targets.size(); ++i)
            if (match[i] != nullptr)
                targets[i].value.copy_(tensor<T>::from_host(reinterpret_cast<const T*>(match[i]->bytes.data()),
                                                            match[i]->bytes.size() / sizeof(T),
                                                            match[i]->shape, targets[i].value.ctx()));
        if (!targets.empty())
            targets[0].value.queue().wait();
        return true;
    }//()



}//eml::dl

#endif //EDERA_MATH_DL_SERIALIZE_H
