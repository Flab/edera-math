//
// Created by Fabio Gagliardi on 12/4/2026.
//
// datasets on the host and batches on the device
//
//  - dataset<T, L>: N samples, every sample has features (type T, shape sample_shape)
//    and a label (type L, shape label_shape: empty for one class index)
//  - data_loader: batches in order or shuffled (a new order at every epoch), copied to the device
//  - readers: CSV files and IDX files (the MNIST format). A problem with the file is not a programming
//    error: the readers print the reason on stderr and return false
//

#ifndef EDERA_MATH_DL_DATA_H
#define EDERA_MATH_DL_DATA_H

#include "eml/dl/tensor.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <utility>



namespace eml::dl{



//======================================================================================================================
//----DATASET
//======================================================================================================================

    template<typename T, typename L = int64_t>
    struct dataset
    {
        array_t<T> features;            ///< size() * prod(sample_shape) values, sample after sample
        array_t<L> labels;              ///< size() * prod(label_shape) values
        shape_t    sample_shape;        ///< shape of one sample, (4) or (1, 28, 28)
        shape_t    label_shape;         ///< shape of one label, () for a class index


        int64_t sample_size() const { return sample_shape.numel(); }
        int64_t label_size()  const { return label_shape.numel(); }
        int64_t size() const { return sample_size() == 0 ? 0 : int64_t(features.size()) / sample_size(); }


        /// aborts if the sizes do not agree
        void check() const
        {
            EML_DL_CHECK(sample_size() > 0 && features.size() % size_t(sample_size()) == 0,
                         "dataset: %zu features for samples %s", features.size(), EML_SHAPE(sample_shape));
            EML_DL_CHECK(labels.size() == size_t(size() * label_size()),
                         "dataset: %zu labels for %lld samples", labels.size(), (long long)size());
        }//()


        /// the samples with the given indices
        dataset subset(const int64_t *_indices, size_t _n) const
        {
            dataset d;
            d.sample_shape = sample_shape;
            d.label_shape  = label_shape;
            const int64_t fs = sample_size(), ls = label_size();
            d.features = make_array<T>(_n * size_t(fs));
            d.labels   = make_array<L>(_n * size_t(ls));
            for (size_t k = 0; k < _n; ++k) {
                const int64_t i = _indices[k];
                EML_DL_CHECK(i >= 0 && i < size(), "dataset::subset: index %lld of %lld samples",
                             (long long)i, (long long)size());
                for (int64_t j = 0; j < fs; ++j)
                    d.features.push(features[size_t(i * fs + j)]);
                for (int64_t j = 0; j < ls; ++j)
                    d.labels.push(labels[size_t(i * ls + j)]);
            }//-
            return d;
        }//()


        /// shuffles and splits: the first part has _fraction of the samples (train, test)
        std::pair<dataset, dataset> split(double _fraction, uint64_t _seed) const
        {
            const size_t n = size_t(size());
            array_t<int64_t> idx = make_array<int64_t>(n);
            for (size_t i = 0; i < n; ++i)
                idx.push(int64_t(i));
            rng{_seed}.shuffle(idx.data(), n);
            double f = _fraction < 0.0 ? 0.0 : (_fraction > 1.0 ? 1.0 : _fraction);
            size_t first = size_t(f * double(n) + 0.5);
            return {subset(idx.data(), first), subset(idx.data() + first, n - first)};
        }//()


        /// every feature becomes (x - mean) / stddev, computed per position of the sample; returns (mean, stddev)
        std::pair<array_t<T>, array_t<T>> standardize()
        {
            static_assert(std::is_floating_point_v<T>, "standardize: floating point only");
            const int64_t fs = sample_size(), n = size();
            array_t<T> mu = filled_array<T>(size_t(fs)), sd = filled_array<T>(size_t(fs));
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < fs; ++j)
                    mu[size_t(j)] += features[size_t(i * fs + j)];
            for (T &m : mu)
                m /= T(max_of<int64_t>(n, 1));
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < fs; ++j) {
                    T d = features[size_t(i * fs + j)] - mu[size_t(j)];
                    sd[size_t(j)] += d * d;
                }//-
            for (T &s : sd) {
                s = T(std::sqrt(double(s) / double(max_of<int64_t>(n, 1))));
                if (s == T(0))
                    s = T(1);
            }//-
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < fs; ++j)
                    features[size_t(i * fs + j)] = (features[size_t(i * fs + j)] - mu[size_t(j)]) / sd[size_t(j)];
            return {std::move(mu), std::move(sd)};
        }//()
    };//[]




//======================================================================================================================
//----DATA LOADER
//======================================================================================================================

    template<typename T, typename L>
    struct batch
    {
        tensor<T> x;        ///< (B, sample shape...)
        tensor<L> y;        ///< (B, label shape...)
    };//[]


    /// for (auto b : loader) { ... b.x, b.y ... }   one pass is one epoch
    template<typename T, typename L = int64_t>
    class data_loader
    {
    public:
        data_loader(const dataset<T, L> &_data, int64_t _batch_size, bool _shuffle = true, uint64_t _seed = 0,
                    bool _drop_last = false, const context_ptr &_ctx = default_context())
            :m_data{&_data}, m_batch{_batch_size}, m_shuffle{_shuffle}, m_seed{_seed}
            ,m_drop_last{_drop_last}, m_ctx{_ctx}
        {
            EML_DL_CHECK(_batch_size > 0, "data_loader: batch size %lld", (long long)_batch_size);
            _data.check();
        }//()

        /// number of batches in one epoch
        int64_t size() const
        {
            int64_t n = m_data->size();
            return m_drop_last ? n / m_batch : (n + m_batch - 1) / m_batch;
        }//()

        /// the batch _i of the current order
        batch<T, L> get(int64_t _i) const
        {
            const int64_t n  = m_data->size();
            const int64_t st = _i * m_batch;
            const int64_t b  = min_of(m_batch, n - st);
            const int64_t fs = m_data->sample_size(), ls = m_data->label_size();
            EML_DL_CHECK(_i >= 0 && b > 0, "data_loader: batch %lld of %lld", (long long)_i, (long long)size());

            array_t<T> x = filled_array<T>(size_t(b * fs));
            array_t<L> y = filled_array<L>(size_t(b * ls));
            for (int64_t k = 0; k < b; ++k) {
                int64_t s = m_order.empty() ? st + k : m_order[size_t(st + k)];
                std::memcpy(x.data() + k * fs, m_data->features.data() + s * fs, size_t(fs) * sizeof(T));
                std::memcpy(y.data() + k * ls, m_data->labels.data()   + s * ls, size_t(ls) * sizeof(L));
            }//-

            shape_t xs{b}, ys{b};
            return {tensor<T>::from_host(x.data(), x.size(), xs.concat(m_data->sample_shape), m_ctx),
                    tensor<L>::from_host(y.data(), y.size(), ys.concat(m_data->label_shape), m_ctx)};
        }//()

        /// a new order for the next epoch (begin() calls it)
        void new_epoch()
        {
            m_order = array_t<int64_t>{};
            if (!m_shuffle)
                return;
            const size_t n = size_t(m_data->size());
            m_order = make_array<int64_t>(n);
            for (size_t i = 0; i < n; ++i)
                m_order.push(int64_t(i));
            rng{m_seed + 0x9E3779B97F4A7C15ull * uint64_t(m_epoch++)}.shuffle(m_order.data(), n);
        }//()


        class iterator
        {
        public:
            iterator(data_loader *_l, int64_t _i) :m_l{_l}, m_i{_i} {}
            batch<T, L> operator *() const { return m_l->get(m_i); }
            iterator& operator ++() { ++m_i; return *this; }
            bool operator !=(const iterator &_o) const { return m_i != _o.m_i; }
        private:
            data_loader *m_l;
            int64_t      m_i;
        };//[]

        iterator begin() { new_epoch(); return {this, 0}; }
        iterator end()   { return {this, size()}; }

    private:
        const dataset<T, L> *m_data;
        int64_t              m_batch;
        bool                 m_shuffle;
        uint64_t             m_seed;
        bool                 m_drop_last;
        context_ptr          m_ctx;
        array_t<int64_t>     m_order;
        int64_t              m_epoch = 0;
    };//[]




//======================================================================================================================
//----TEXT FILES
//======================================================================================================================

    namespace detail{

        /// reads one line (without the '\n' and the '\r'); false at the end of the file
        inline bool read_line(std::FILE *_f, string_t &_line)
        {
            _line.reset();
            char buf[1024];
            bool any = false;
            while (std::fgets(buf, sizeof(buf), _f)) {
                any = true;
                size_t n = std::strlen(buf);
                bool end = n > 0 && buf[n - 1] == '\n';
                if (end)
                    buf[--n] = '\0';
                if (n > 0 && buf[n - 1] == '\r')
                    buf[--n] = '\0';
                _line.append_frw(buf);
                if (end)
                    break;
            }//-
            return any;
        }//()

        inline bool blank(const char *_s)
        {
            for (; *_s; ++_s)
                if (*_s != ' ' && *_s != '\t')
                    return false;
            return true;
        }//()

    }//{}




//======================================================================================================================
//----CSV
//======================================================================================================================

    /// numbers separated by _sep, one sample per line; the column _label_column (negative: from the end)
    /// is the label, the others are the features. empty lines are skipped
    template<typename T, typename L = int64_t>
    bool read_csv(const char *_path, dataset<T, L> &_out, int _label_column = -1, bool _header = false, char _sep = ',')
    {
        detail::file_guard g{std::fopen(_path, "r")};
        if (!g.f)
            return detail::io_error("read_csv: cannot open %s", _path);

        dataset<T, L> d;
        d.features = make_array<T>(1024);
        d.labels   = make_array<L>(256);
        string_t line;
        size_t cols = 0, number = 0;
        array_t<double> v = make_array<double>(64);

        if (_header && detail::read_line(g.f, line))
            ++number;
        while (detail::read_line(g.f, line)) {
            ++number;
            if (detail::blank(line.c_str()))
                continue;

            v.clear();
            const char *p = line.c_str();
            while (true) {
                char *end = nullptr;
                double x = std::strtod(p, &end);
                while (*end == ' ' || *end == '\t')
                    ++end;
                if (end == p || (*end != _sep && *end != '\0'))
                    return detail::io_error("read_csv: line %zu of %s has a value that is not a number", number, _path);
                v.push_expand(x);
                if (*end == '\0')
                    break;
                p = end + 1;
            }//--

            if (cols == 0)
                cols = v.size();
            if (v.size() != cols || cols < 2)
                return detail::io_error("read_csv: line %zu of %s has %zu columns", number, _path, v.size());

            int lc = _label_column < 0 ? int(cols) + _label_column : _label_column;
            EML_DL_CHECK(lc >= 0 && lc < int(cols), "read_csv: label column %d with %zu columns", _label_column, cols);
            for (size_t c = 0; c < cols; ++c) {
                if (int(c) == lc)
                    d.labels.push_expand(L(v[c]));
                else
                    d.features.push_expand(T(v[c]));
            }//--
        }//-
        d.sample_shape = shape_t{int64_t(cols > 0 ? cols - 1 : 0)};
        d.label_shape  = shape_t{};
        _out = std::move(d);
        return true;
    }//()




//======================================================================================================================
//----IDX  (MNIST, Fashion-MNIST)
//======================================================================================================================

    namespace detail{

        inline bool read_be32(std::FILE *_f, uint32_t &_v)
        {
            unsigned char b[4];
            if (std::fread(b, 1, 4, _f) != 4)
                return false;
            _v = uint32_t(b[0]) << 24 | uint32_t(b[1]) << 16 | uint32_t(b[2]) << 8 | uint32_t(b[3]);
            return true;
        }//()

    }//{}


    /// an IDX file of unsigned bytes: the values and the shape
    inline bool read_idx(const char *_path, array_t<uint8_t> &_values, shape_t &_shape)
    {
        detail::file_guard g{std::fopen(_path, "rb")};
        if (!g.f)
            return detail::io_error("read_idx: cannot open %s", _path);
        uint32_t magic = 0;
        if (!detail::read_be32(g.f, magic) || (magic >> 8) != 0x08)          // 0x0000 08 rank: unsigned byte
            return detail::io_error("read_idx: %s is not an IDX file of unsigned bytes", _path);
        uint32_t rank = magic & 0xFF;
        if (rank > uint32_t(max_rank))
            return detail::io_error("read_idx: rank %u in %s", rank, _path);

        _shape = shape_t{};
        int64_t n = 1;
        for (uint32_t i = 0; i < rank; ++i) {
            uint32_t d = 0;
            if (!detail::read_be32(g.f, d))
                return detail::io_error("read_idx: %s is truncated", _path);
            _shape.push_back(int64_t(d));
            n *= int64_t(d);
        }//-
        _values = filled_array<uint8_t>(size_t(n));
        if (n > 0 && std::fread(_values.data(), 1, size_t(n), g.f) != size_t(n))
            return detail::io_error("read_idx: %s is truncated", _path);
        return true;
    }//()


    /// MNIST images and labels (the uncompressed files): samples (1, 28, 28) with values in [0, 1]
    template<typename T>
    bool read_mnist(const char *_images, const char *_labels, dataset<T, int64_t> &_out)
    {
        shape_t is, ls;
        array_t<uint8_t> img, lab;
        if (!read_idx(_images, img, is) || !read_idx(_labels, lab, ls))
            return false;
        if (is.size() != 3 || ls.size() != 1 || is[0] != ls[0])
            return detail::io_error("read_mnist: images %s and labels %s", EML_SHAPE(is), EML_SHAPE(ls));

        dataset<T, int64_t> d;
        d.sample_shape = shape_t{1, is[1], is[2]};
        d.label_shape  = shape_t{};
        d.features = make_array<T>(img.size());
        for (uint8_t b : img)
            d.features.push(T(b) / T(255));
        d.labels = make_array<int64_t>(lab.size());
        for (uint8_t b : lab)
            d.labels.push(int64_t(b));
        _out = std::move(d);
        return true;
    }//()



}//{}

#endif //EDERA_MATH_DL_DATA_H
